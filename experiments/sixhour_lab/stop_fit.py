"""Estimate the additional value of tolerating a loss from the stop-time prefix."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from experiments.poi_reversal_cost.report import summarize
from .underwater import joined
from .weekly import OUT,scores
from .profile_fit import blocks,SPLITS


def estimates(stops,columns,clock,memory):
    x=stops[columns].to_numpy(dtype=float)
    y=(stops.wide-stops.tight).to_numpy()
    z=(stops.hold-stops.tight).to_numpy()
    pred=np.full((len(x),2),np.nan)
    for prior,new in blocks(stops,clock,memory):
        for n,target in enumerate((y,z)):
            take=prior&np.isfinite(target)
            if take.sum()<25: continue
            impute=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
            past=impute.fit_transform(x[take])
            scale=StandardScaler().fit(past)
            xs=scale.transform(past).clip(-5,5)
            xx=scale.transform(impute.transform(x[new])).clip(-5,5)
            pred[new,n]=Ridge(alpha=100.).fit(xs,target[take]).predict(xx)
    return pred


def run():
    f=joined().sort_values("signal").reset_index(drop=True)
    snap=pd.read_parquet(OUT/"stop_snapshots.parquet")
    stop=f[f.tight_status==2].merge(snap,on="id",validate="one_to_one")
    cal=pd.read_csv(OUT.parent/"session_poi_profile/sessions.csv").day
    thresholds={q:f.loc[f.split=="train","prob"].quantile(q) for q in (.25,.75)}
    prefix=["room_now","elapsed","actual_loss","remain","minutes","peak_gain","payload_spread"]
    extra=[c for c in snap if c.startswith(("drift","eff","flips","width","vol","imb","impact"))]
    results=[]; predictions=[]; ledgers=[]
    def evaluate(policy,pick):
        chosen=f.id.map(pd.Series(pick,index=stop.id)).fillna("tight")
        pnl=f.tight.copy()
        end=f.tight_end.copy()
        for arm in ("wide","hold"):
            mask=chosen.eq(arm)
            pnl.loc[mask]=f.loc[mask,arm]
            end.loc[mask]=f.loc[mask,arm+"_end"]
        data=f.assign(pnl=pnl,end=end,chosen=chosen)
        for q,threshold in thresholds.items():
            for sp,a,b in SPLITS:
                g=data[data.day.between(a,b)&(data.prob>=threshold)]
                _,led,d=summarize(g,cal[cal.between(a,b)])
                d.index=pd.to_datetime(d.index)
                results.append(dict(policy=policy,quantile=q,split=sp,interventions=led.chosen.ne("tight").sum(),**scores(d.net,d.attempts)))
                ledgers.append(d.reset_index().assign(split=sp,quantile=q,policy=policy))
    for arm in ("tight","wide","hold"):
        evaluate(arm,np.full(len(stop),arm))
    for name,cols in (("context",prefix),("with_flow",prefix+extra)):
        for clock,memory in (("frozen",0),("daily",84),("weekly",84)):
            p=estimates(stop,cols,clock,memory)
            predictions.append(stop[["id","day","decision"]].assign(features=name,clock=clock,wide=p[:,0],hold=p[:,1]))
            evaluate(f"{name}_{clock}_max8",np.where(p[:,0]>0,"wide","tight"))
            choice=np.argmax(np.column_stack([np.zeros(len(stop)),np.nan_to_num(p,nan=-np.inf)]),axis=1)
            evaluate(f"{name}_{clock}_free",np.array(["tight","wide","hold"])[choice])
    pd.DataFrame(results).to_csv(OUT/"stop_scores.csv",index=False)
    pd.concat(predictions).to_parquet(OUT/"stop_predictions.parquet",index=False)
    pd.concat(ledgers).to_parquet(OUT/"stop_daily.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
