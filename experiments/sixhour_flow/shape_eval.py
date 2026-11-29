"""Test whether successively closer confirmed approaches improve first-passage estimates."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT
from .event_models import read,GEOM,FLOW
from .models import encode,forecasts,partition
from .poc import POC
from .shape import SHAPE,COLS
from .attribution import interval


def load():
    p=pd.concat([pd.read_parquet(x) for x in sorted(POC.glob("*.parquet"))],ignore_index=True)
    s=pd.concat([pd.read_parquet(x) for x in sorted(SHAPE.glob("*.parquet"))],ignore_index=True)
    assert set(p.uid+"/"+p.kind)==set(s.uid+"/"+s.kind)
    x=read()
    return p.rename(columns={"side":"toward_side"}).merge(s,on=["uid","kind"],validate="one_to_one").merge(
        x,on=["uid","date","decision_ns","unit"],validate="many_to_one")


def run():
    f=load()
    f["split"]=f.date.map(partition)
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    f["d_bin"]=np.floor(f.dist).astype(int)
    f["u_bin"]=np.minimum(4,np.floor(f.unit)).astype(int)
    f["h_bin"]=(f.nyhour//3).astype(int)
    f["first_in"]=(f["first"]==1).astype(float).where(f["first"].notna())
    f["signed_pay"]=f.toward_fixed-f.mirror_fixed
    measured=[];scores=[]
    strata=["d_bin","u_bin","h_bin","aligned","toward_side"]
    variables=["approach_growth","rejection_growth","excursion_growth"]
    for kind,g in f.groupby("kind"):
        g=g.sort_values("decision_ns").reset_index(drop=True)
        for split,block in g.groupby("split"):
            for feature in variables:
                z=block.copy()
                z["regime"]=np.where(z[feature]<=-.5,"shrinks",np.where(z[feature]>=.5,"grows","other"))
                subset=z[z.regime!="other"]
                for tag in ("first_in","eventual","toward_fixed","signed_pay"):
                    agg=subset.groupby([*strata,"regime"])[tag].agg(["mean","count"]).unstack()
                    if ("mean","shrinks") not in agg or ("mean","grows") not in agg:continue
                    counts=agg["count"].min(axis=1,skipna=False)
                    valid=(counts>=2)&agg["mean"].notna().all(axis=1)
                    diff=agg["mean"].shrinks-agg["mean"].grows
                    measured.append(dict(kind=kind,split=split,feature=feature,target=tag,candidates=len(z),
                                         available=z[feature].notna().sum(),classified=len(subset),matched=counts[valid].sum(),
                                         shrinking_minus_growing=np.average(diff[valid],weights=counts[valid]) if valid.any() else np.nan,
                                         shrinking=subset[subset.regime=="shrinks"][tag].mean(),
                                         growing=subset[subset.regime=="grows"][tag].mean()))
        g["norm_dist"]=g.dist/g.unit
        for col in ("book_now","book10","book60","book_change","vw_gap","vw_lon"):
            g[col]*=g.aligned
        for w in (15,60,300):
            for c in ("net","impact","efficiency","signed","gap_to_print"):
                g[f"w{w}_{c}"]*=g.aligned
        b=GEOM+["dist","norm_dist","aligned"]+[kind+"_"+k for k in ("dwell","visits","dwell_now","approach")]+FLOW
        for tag in ("first_in","eventual","toward_fixed","signed_pay"):
            y=g[tag].to_numpy()
            ref=None
            for tier,cols in (("causal_current",b),("prior_approaches",b+COLS)):
                x=encode(g,cols)
                fit=forecasts(x,g,np.clip(y,-25,25))[:,1]
                if tag in ("first_in","eventual"):
                    fit=np.clip(fit,0,1)
                    loss=(fit-y)**2
                else:
                    loss=np.abs(fit-y)
                if ref is None:ref=loss
                for split in ("cal","test","sep"):
                    keep=(g.split==split).to_numpy()&np.isfinite(y)
                    deltas=pd.Series((ref-loss)[keep]).groupby(g.week[keep].to_numpy()).mean()
                    lo,hi,mn,mx=interval(deltas)
                    scores.append(dict(kind=kind,split=split,tier=tier,target=tag,rows=keep.sum(),
                                       loss=loss[keep].mean(),rank=spearmanr(fit[keep],y[keep]).statistic,
                                       weekly_gain=deltas.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
    pd.DataFrame(measured).to_csv(OUT/"shape_matched.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"shape_forecasts.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
