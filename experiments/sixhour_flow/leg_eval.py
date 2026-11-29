"""Read the sequence heads as a forecaster and as an executable one-position policy."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .event_models import read
from .features import OUT
from .models import partition
from .event_eval import scored,expand,hash_coin
from .attribution import interval
from .micro_labels import MICRO


def prior_gate(dates,rank):
    days=np.unique(dates)
    select=np.zeros(len(dates),bool)
    for i,d in enumerate(days):
        if i<15: continue
        previous=(dates<d)&(dates>=days[max(0,i-40)])
        threshold=max(0.,np.quantile(rank[previous],.98))
        select[dates==d]=rank[dates==d]>threshold
    return select


def run():
    base=read()
    base["split"]=base.date.map(partition)
    f=base[base.split!="train"].reset_index(drop=True)
    m=pd.concat([pd.read_parquet(p,columns=["uid","pace12_s"]) for p in sorted(MICRO.glob("*.parquet"))])
    f=f.merge(m,on="uid",validate="one_to_one")
    r=pd.read_parquet(OUT/"event_ridge.parquet").set_index("uid").loc[f.uid]
    weeks=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    days=sorted(f.date.unique())
    targets={"pace":np.log1p(f.pace12_s),"favourable":f.y_with_fixed_100_status.eq(1).astype(float).where(f.y_with_fixed_100_status>=0),
             "adverse":f.y_with_fixed_100_status.eq(2).astype(float).where(f.y_with_fixed_100_status>=0),
             "signed_cash":f.y_with_fixed_100_cash-f.y_against_fixed_100_cash}
    files=sorted(OUT.glob("legseq_*_*.parquet"))
    new={};scores=[];acc=[];weekrows=[];checks=[];daily_frames=[]
    for path in files:
        _,style,seed=path.stem.split("_")
        z=pd.read_parquet(path).set_index("uid").loc[f.uid].reset_index(drop=True)
        for fit in ("frozen","week"):
            cache={}
            for tag,y in targets.items():
                p=z["with_fixed_"+fit]-z["against_fixed_"+fit] if tag=="signed_cash" else z[tag+"_"+fit]
                loss=(y-p)**2 if tag in ("favourable","adverse") else (y-p).abs()
                cache[tag]=loss
                for split in ("cal","test","sep"):
                    v=(f.split==split)&y.notna()
                    scores.append(dict(style=style,seed=seed,fit=fit,target=tag,split=split,n=v.sum(),loss=loss[v].mean(),
                                       rank=spearmanr(y[v],p[v]).statistic))
            for arm in ("fixed","runner"):
                a=z["with_"+arm+"_"+fit].to_numpy()
                b=z["against_"+arm+"_"+fit].to_numpy()
                side=a>=b;rank=np.maximum(a,b)
                new[(style,seed,fit,arm)]=(side,rank,cache)
                for tag,signal in (("forecast",rank),("q98",np.where(prior_gate(f.date.to_numpy(),rank),rank,-np.inf))):
                    d,tr=scored(f,side,arm,100,signal,days)
                    meta=dict(model=style+"_"+seed,fit=fit,arm=arm,lat=100,control=tag)
                    rr,ww=expand(d,tr,meta);acc.extend(rr);weekrows.extend(ww)
                    daily_frames.append(d.assign(**meta))
    for (style,seed,fit,arm),(side,rank,cache) in new.items():
        if style!="ordered":continue
        other={"ordered":side,"coin":hash_coin(f.decision_ns.to_numpy()),"mirror":~side,
               "ridge":r[f"full_with_{arm}_{fit}"].to_numpy()>=r[f"full_against_{arm}_{fit}"].to_numpy()}
        for tag in ("scramble","pooled","last"):
            if (tag,seed,fit,arm) in new:
                other[tag]=new[(tag,seed,fit,arm)][0]
                if arm=="fixed":
                    for target,diff in cache.items():
                        delta=new[(tag,seed,fit,arm)][2][target]-diff
                        for split in ("cal","test","sep"):
                            ids=f.split.eq(split)
                            block=delta[ids].groupby(weeks[ids]).mean()
                            lo,hi,mn,mx=interval(block)
                            checks.append(dict(seed=seed,fit=fit,control=tag,target=target,split=split,weeks=len(block),
                                               mean_week_gain=block.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
        for tag,v in other.items():
            d,tr=scored(f,v,arm,100,rank,days,lock=True)
            rr,ww=expand(d,tr,dict(model=style+"_"+seed,fit=fit,arm=arm,lat=100,control="same_"+tag))
            acc.extend(rr);weekrows.extend(ww)
    pd.DataFrame(scores).to_csv(OUT/"leg_scores.csv",index=False)
    pd.DataFrame(acc).to_csv(OUT/"leg_accounts.csv",index=False)
    pd.concat(weekrows).to_csv(OUT/"leg_weeks.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"leg_order_ablation.csv",index=False)
    pd.concat(daily_frames,ignore_index=True).to_parquet(OUT/"leg_daily.parquet",index=False)


if __name__=="__main__":
    run()
