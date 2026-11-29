"""Profile observable inputs and compare discrimination within distance/time buckets."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .dataset import GEOM,OUT,SNAP


def profile(f):
    x=np.load(OUT/"streams.npz")
    store=[]
    for (split,first),g in f.groupby(["split",f.n.eq(1)]):
        raw=pd.DataFrame(x["snap"][g.index],columns=SNAP)
        geo=g[GEOM].reset_index(drop=True)
        frame=pd.concat([geo,raw],axis=1)
        frame["renko_tokens"]=g.nr.to_numpy();frame["clock_tokens"]=g.nc.to_numpy()
        for name,v in frame.items():
            store.append(dict(split=split,first=first,input=name,n=len(v),available=v.count(),missing_rate=v.isna().mean(),
                              p05=v.quantile(.05),p25=v.quantile(.25),p50=v.median(),p75=v.quantile(.75),p95=v.quantile(.95)))
    pd.DataFrame(store).to_csv(OUT/"input_semantics.csv",index=False)


def conditional(f,forecasts,section):
    p=forecasts[forecasts.strategy.eq("frozen")].pivot(index="id",columns="mode",values="returned")
    g=f.set_index("id").join(p,how="inner")
    g["goal"]=pd.cut(g.remain,[-np.inf,2.5,4,8,np.inf],labels=["<=2.5","2.5-4","4-8",">8"])
    g["window"]=pd.cut(g.minutes,[-np.inf,10,30,90,np.inf],labels=["<=10","10-30","30-90",">90"])
    groups=[]
    for (split,first,goal,window),v in g.groupby(["split",g.n.eq(1),"goal","window"],observed=True):
        known=v.dropna(subset=["ret","geometry","gru"])
        row=dict(split=split,first=first,goal=goal,window=window,n=len(known),return_rate=known.ret.mean(),pnl4=v.pnl4.mean())
        for model in ["geometry","snapshot","set","gru"]:
            if model not in known: continue
            row[model+"_brier"]=np.mean((known[model]-known.ret)**2)
            row[model+"_auc"]=roc_auc_score(known.ret,known[model]) if known.ret.nunique()==2 else np.nan
        if len(known): row["gru_brier_gain_vs_geometry"]=row["geometry_brier"]-row["gru_brier"]
        groups.append(row)
    pd.DataFrame(groups).to_csv(OUT/(section+"_goal_time_bins.csv"),index=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("section",choices=["historical","forward_adaptive"])
    section=p.parse_args().section
    if section=="historical":
        f=pd.read_parquet(OUT/"rows.parquet")
        profile(f)
        scores=pd.concat([pd.read_parquet(OUT/(m+"_predictions.parquet")) for m in ["geometry","snapshot","set","gru"]])
    else:
        f=pd.read_parquet(OUT/"forward_all_rows.parquet")
        scores=pd.read_parquet(OUT/"forward_adaptive_predictions.parquet")
    conditional(f,scores,section)
