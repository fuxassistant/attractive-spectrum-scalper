"""Separately predict signed payoff and executable reachability at a published profile."""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .weekly import OUT,scores
from experiments.poi_reversal_cost.report import summarize

COORDS=["room","side","minutes_left","hour_utc","spread","range15"]
PRICE=["range3","speed3","path_eff","flips","range_ratio","spread_before"]
MAP=["overlap","overlap_change","center_gap","migration","older_migration",
    "dwell_frac","vol_frac","vol3","vol_ratio","per_volume"]
BLOCKS={"geometry":COORDS,"price":COORDS+PRICE,"mosaic":COORDS+PRICE+MAP}
ARMS=("back2","away2","back4","away4")
SPLITS=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"))


def prepare(g,cols):
    x=g[cols].copy()
    if "vol3" in x: x["vol3"]=np.log1p(x.vol3)
    return x.to_numpy(dtype=float)


def predict(x,y,train,test,method,weights=None):
    keep=train & np.isfinite(y)
    if keep.sum()<30: return np.full(test.sum(),np.nan)
    if weights is None: weights=np.ones(len(y))
    if method=="ridge":
        scale=StandardScaler().fit(x[keep],sample_weight=weights[keep])
        tr=scale.transform(x[keep]).clip(-6,6)
        new=scale.transform(x[test]).clip(-6,6)
        reg=Ridge(alpha=80)
    else:
        tr,new=x[keep],x[test]
        reg=HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=7,min_samples_leaf=45,
            learning_rate=.065,l2_regularization=12,early_stopping=False,random_state=2501)
    return reg.fit(tr,y[keep],sample_weight=weights[keep]).predict(new)


def blocks(g,clock,memory):
    dates=pd.DatetimeIndex(pd.to_datetime(g.day))
    hold=dates>=pd.Timestamp("2026-04-01")
    keys=(dates.to_period("W-SUN").start_time if clock=="weekly" else dates)
    if clock=="frozen":
        yield (dates<pd.Timestamp("2026-04-01")),hold
        return
    for key in keys[hold].unique():
        within=hold&(keys==key)
        history=dates<dates[within].min()
        if memory: history &= dates>=dates[within].min()-pd.Timedelta(days=memory)
        yield history,within


def infer(g,features,method,clock,memory):
    x=prepare(g,features)
    outputs=pd.DataFrame(index=g.index)
    for arm in ARMS:
        for target in ("pay","take"):
            outputs[arm+"_"+target]=np.nan
    for hist,future in blocks(g,clock,memory):
        for arm in ARMS:
            observed=g[arm].to_numpy()
            hit=np.where(np.isfinite(observed),g[arm+"_status"].eq("TAKE").astype(float),np.nan)
            for tag,y in (("pay",observed),("take",hit)):
                p=predict(x,y,hist,future,method)
                outputs.loc[future,arm+"_"+tag]=p
    return outputs


def add_account(records,ledgers,g,tag,arms,eligible,calendar):
    s=g.loc[eligible,["id","day","signal"]].copy()
    ix=np.flatnonzero(eligible)
    js=np.array([ARMS.index(a) for a in arms[eligible]],dtype=int)
    s["pnl"]=g[list(ARMS)].to_numpy()[ix,js]
    s["end"]=g[[a+"_end" for a in ARMS]].to_numpy()[ix,js]
    for sp,start,stop in SPLITS:
        days=calendar[(calendar>=start)&(calendar<=stop)]
        part=s[s.day.between(start,stop)]
        _,_,d=summarize(part,days)
        d.index=pd.to_datetime(d.index)
        records.append(dict(split=sp,policy=tag,**scores(d.net,d.attempts)))
        ledgers.append(d.reset_index().assign(split=sp,policy=tag))


def run(bank,method,clock,memory,feature):
    f=pd.read_parquet(OUT/"profile_routes.parquet")
    g=f[f.bank==bank].sort_values("signal").reset_index(drop=True)
    from experiments.poi_reversal_cost.build import OUT as OLD
    calendar=pd.read_csv(OLD.parent/"session_poi_profile/sessions.csv").day
    preds=infer(g,BLOCKS[feature],method,clock,memory)
    base=f"{bank}_{method}_{clock}{memory}_{feature}"
    target=OUT/"models"
    target.mkdir(exist_ok=True)
    scores_out=[];ledgers=[];forecast=[]
    for cap in (2,4):
        ab=[f"back{cap}",f"away{cap}"]
        q=preds[[a+"_pay" for a in ab]].to_numpy()
        active=np.all(np.isfinite(q),axis=1)
        best=np.argmax(np.nan_to_num(q,nan=-1e9),axis=1)
        for name,choice,mask in [("back",np.zeros(len(g),int),active),("away",np.ones(len(g),int),active),
                                ("choose",best,active),("positive",best,active&(np.max(q,axis=1)>0)),
                                ("back_positive",np.zeros(len(g),int),active&(q[:,0]>0))]:
            add_account(scores_out,ledgers,g,f"{base}_{cap}_{name}",np.array(ab)[choice],mask,calendar)
        for sp,start,stop in SPLITS:
            mask=g.day.between(start,stop)
            for arm in ab:
                valid=mask & g[arm].notna() & preds[arm+"_take"].notna()
                y=g.loc[valid,arm+"_status"].eq("TAKE").astype(float)
                yy=g.loc[valid,arm]; pp=preds.loc[valid,arm+"_pay"]
                prob=preds.loc[valid,arm+"_take"].clip(0,1)
                forecast.append(dict(split=sp,arm=arm,n=len(y),pay_rank=yy.corr(pp,method="spearman"),
                    take_rank=y.corr(prob,method="spearman"),brier=np.mean((y-prob)**2)))
    pd.concat([g[["id","day","signal"]],preds],axis=1).to_parquet(target/(base+"_pred.parquet"),index=False)
    pd.concat(ledgers).to_parquet(target/(base+"_days.parquet"),index=False)
    pd.DataFrame(forecast).to_csv(target/(base+"_forecast.csv"),index=False)
    pd.DataFrame(scores_out).to_csv(target/(base+"_scores.csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bank",default="volume")
    parser.add_argument("--method",default="ridge")
    parser.add_argument("--clock",default="weekly")
    parser.add_argument("--memory",type=int,default=84)
    parser.add_argument("--feature",default="mosaic")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(**vars(args))
