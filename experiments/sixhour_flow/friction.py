"""Estimate realized taker friction from simultaneous opposite-side native timed marks."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT,NS
from .event_models import read,TIERS
from .micro_labels import MICRO
from .models import encode,forecasts,partition,TRAIN_END
from .event_eval import scored,expand


def run():
    f=read()
    micros=pd.concat([pd.read_parquet(p,columns=["uid","t1_with","t1_against","t30_with","t30_against"]) for p in sorted(MICRO.glob("*.parquet"))],ignore_index=True)
    f=f.merge(micros,on="uid",validate="one_to_one")
    for w in (1,30):
        f[f"cost{w}"]=-(f[f"t{w}_with"]+f[f"t{w}_against"])/2
        assert (f[f"cost{w}"].dropna()>=.1-1e-7).all()
    clock={d:pd.Timestamp(d+" 08:30",tz="America/New_York").value for d in f.date.unique()}
    off=(f.decision_ns-f.date.map(clock))/NS
    f["dist830"]=np.log1p(np.abs(off))
    f["at830"]=(off.abs()<=10).astype(float)
    f["after830"]=((off>=0)&(off<=60)).astype(float)
    f["relative_spread"]=f.spread_now/f.unit
    f["spread_widening"]=f.spread_now/f.w60_spread_mean.clip(lower=.1)
    f["split"]=f.date.map(partition)
    test=f.split!="train";g=f[test].reset_index(drop=True)
    cols=["spread_now","w15_spread_mean","w60_spread_mean","spread_widening","relative_spread","dist830","at830","after830"]
    cov={"spread_clock":cols,"with_flow":list(dict.fromkeys(cols+TIERS["full"]))}
    scores=[];events=[];curves={}
    train=(f.date<TRAIN_END).to_numpy()
    for target in ("cost1","cost30"):
        y=f[target].to_numpy();q=np.nanquantile(y[train],.95)
        costly=np.where(np.isfinite(y),(y>=q-1e-8).astype(float),np.nan)
        for name,features in cov.items():
            x=encode(f,features)
            cost=np.maximum(.1,forecasts(x,f,np.clip(y,.1,5))[test,1])
            prob=np.clip(forecasts(x,f,costly)[test,1],0,1)
            curves[target,name]=cost
            for split in ("cal","test","sep"):
                useful=(g.split==split).to_numpy()&np.isfinite(y[test])
                target_cash=y[test][useful];p=cost[useful];ev=costly[test][useful]
                base=g.spread_now.to_numpy()[useful]
                scores.append(dict(target=target,tier=name,split=split,rows=len(p),costly_cut=q,p_costly=ev.mean(),
                    mae=np.mean(np.abs(target_cash-p)),naive_spread_mae=np.mean(np.abs(target_cash-base)),
                    rank=spearmanr(target_cash,p).statistic,costly_brier=np.mean((ev-prob[useful])**2)))
    for split,sg in f.groupby("split"):
        for desc,mask in (("all",np.ones(len(sg),bool)),("within10s830",sg.at830.to_numpy()==1),
                          ("after60s830",sg.after830.to_numpy()==1),("spread_gt1",sg.spread_now.to_numpy()>1.)):
            part=sg[mask]
            if not len(part):continue
            events.append(dict(split=split,group=desc,n=len(part),offer_spread=part.spread_now.median(),
                cost1_median=part.cost1.median(),cost1_mean=part.cost1.mean(),cost1_q95=part.cost1.quantile(.95),
                cost1_max=part.cost1.max(),fixed_with=part.y_with_fixed_100_cash.mean(),
                fixed_against=part.y_against_fixed_100_cash.mean()))
    predicts=pd.read_parquet(OUT/"event_ridge.parquet").set_index("uid").loc[g.uid]
    a=predicts.full_with_fixed_day.to_numpy();b=predicts.full_against_fixed_day.to_numpy()
    side=a>=b;rank=np.maximum(a,b);days=sorted(g.date.unique())
    quant=np.quantile(f.loc[train,"relative_spread"],.75)
    expensive=np.nanquantile(f.loc[train,"cost1"],.90)
    gate={"base":np.ones(len(g),bool),"unit_cost":g.relative_spread.to_numpy()<=quant,
          "unchanged_spread":g.spread_widening.to_numpy()<=1.,
          "predicted_friction":curves["cost1","with_flow"]<=expensive,
          "outside_clock":(g.at830==0).to_numpy(),
          "joint":(g.relative_spread.to_numpy()<=quant)&(curves["cost1","with_flow"]<=expensive)}
    meta=[];weekly=[]
    for k,admit in gate.items():
        dd,tr=scored(g,side,"fixed",100,np.where(admit,rank,-np.inf),days)
        rr,ww=expand(dd,tr,dict(model="full",fit="day",arm="fixed",lat=100,control=k))
        meta.extend(rr);weekly.extend(ww)
    pd.DataFrame(scores).to_csv(OUT/"friction_skill.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"friction_clocks.csv",index=False)
    pd.DataFrame(meta).to_csv(OUT/"friction_accounts.csv",index=False)
    pd.concat(weekly).to_csv(OUT/"friction_weeks.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
