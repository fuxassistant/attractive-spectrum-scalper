"""Rolling decisions use only trades with terminal publications before their update."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .paths import OUT,BASE

POSITION=["gain","giveback","mae","elapsed"]
GEOMETRY=POSITION+["spread","gap","distance","target_age","target_days","remaining","kind","clock"]
FULL=GEOMETRY+["range5","eff5","move5","range30","eff30","move30","range120","eff120",
               "move120","range300","eff300","move300"]


def design(f,cols):
    return pd.get_dummies(f[cols],dtype=float).replace([np.inf,-np.inf],np.nan)


def fit(train,x,y,valid):
    if train.sum()<40 or not valid.any(): return np.zeros(valid.sum())
    a=x.loc[train]
    median=a.median().fillna(0.)
    scale=(a.quantile(.75)-a.quantile(.25)).replace(0.,np.nan).fillna(1.)
    def scale_rows(rows):
        values=x.loc[rows]
        return np.c_[((values.fillna(median)-median)/scale).clip(-6,6).to_numpy(),
                     values.isna().to_numpy(dtype=float)]
    low,high=y[train].quantile([.01,.99])
    model=Ridge(alpha=60.).fit(scale_rows(train),y[train].clip(low,high))
    return model.predict(scale_rows(valid))


def run(frame=None,output=None,apply_splits=None):
    f=(pd.read_parquet(OUT/"paths.parquet") if frame is None else frame).reset_index(drop=True)
    eligible=f.contact.ge(0)&f.distance.notna()&f.gain.gt(0)
    unit=f.cap.eq(4)
    utc=pd.to_datetime(f.day,utc=True)
    # Normalize to ns even on pandas versions with microsecond UTC defaults.
    day=pd.Series([k.value for k in utc],index=f.index)
    week=day-utc.dt.weekday*86400*10**9
    first_cal=pd.Timestamp("2026-04-01",tz="UTC").value
    scheduled=f.split.ne("train") if apply_splits is None else f.split.isin(apply_splits)
    days=np.sort(day.unique())
    records=[]
    for variant,cols in (("pos",POSITION),("geometry",GEOMETRY),("full",FULL)):
        x=design(f,cols)
        for cadence in ("frozen","daily","weekly"):
            groups=day if cadence=="daily" else week
            if cadence=="frozen":
                groups=pd.Series(first_cal,index=f.index)
            for cut in sorted(groups[scheduled].unique()):
                dates=days[days<cut]
                hist=day<cut
                if cadence!="frozen" and len(dates)>60:
                    hist=hist & day.ge(dates[-60])
                apply=eligible&scheduled&groups.eq(cut)
                if not apply.any():continue
                pred=f.loc[apply,["id","day","split","cap","contact","distance","spread","gain"]].copy()
                pred["variant"]=variant;pred["cadence"]=cadence;pred["cutoff"]=cut
                for arm in ("next","trail"):
                    y=f[arm]-f.close
                    mature=f[arm+"_end"].ge(0)&f[arm+"_end"].lt(cut)&f.close_end.lt(cut)
                    train=unit&eligible&hist&mature&y.notna()
                    pred["pred_"+arm]=fit(train,x,y,apply)
                    pred["n_"+arm]=int(train.sum())
                    pred["last_"+arm]=int(f.loc[train,arm+"_end"].max()) if train.any() else -1
                    if train.any():
                        assert pred["last_"+arm].iloc[0]<cut<=f.loc[apply,"contact"].min()
                records.append(pred)
    pd.concat(records,ignore_index=True).to_parquet(OUT/"predictions.parquet" if output is None else output,index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1): run()
