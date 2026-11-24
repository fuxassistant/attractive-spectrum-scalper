"""One-minute reachability of a frozen five-minute trade VWAP from its outer band in GC."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss
from .protection import OUT

def run():
    path=Path("data/derived/feature_week_v2/final_parallel2/days")
    simple=["displacement_15s","path_15s","efficiency_15s","spread_ticks"]
    rich=simple+[f"vwap_exact_{w}s_{k}" for w in (60,300,900) for k in
                 ("z","sigma_ticks","center_change_5s_ticks","sigma_change_5s_ticks","volume_rate","z_change_price_part_5s")]
    center="vwap_exact_300s_center"
    rows=[]
    for day in sorted(path.iterdir()):
        cols=rich+[center]
        f=pd.read_parquet(day/"features.parquet",columns=["t_ns","epoch","admissible","available_ns",*cols,*[x+"__known" for x in cols]])
        b=pd.read_parquet(day/"fast.parquet",columns=["t_ns","epoch","valid","mid","available_ns"])
        f=f.merge(b,on=["t_ns","epoch"],validate="1:1",suffixes=("","_price"))
        t=f.t_ns.to_numpy()
        valid=(f.admissible & f.valid & (f.available_ns<t+10**9)&(f.available_ns_price<t+10**9)).to_numpy()
        future_quote=f.valid.to_numpy() & np.isfinite(f.mid.to_numpy()) & (f.available_ns_price.to_numpy()<t+10**9)
        valid &= f[[x+"__known" for x in cols]].all(axis=1).to_numpy()
        x=f[rich].to_numpy()
        mid=f.mid.to_numpy()
        for i in np.where((t//10**9%60==0)&(f.vwap_exact_300s_z.abs()>=1))[0]:
            if i<55 or i+61>=len(f): continue
            sl=slice(i-55,i+62)
            if not valid[i-55:i+1].all() or not future_quote[i+1:i+62].all() or np.any(np.diff(t[sl])!=10**9) or f.epoch.iat[i-55]!=f.epoch.iat[i+61]: continue
            sign=np.sign(mid[i]-f[center].iat[i])
            y=np.any(sign*(mid[i+2:i+62]-f[center].iat[i])<=0)
            rows.append((day.name,y,x[i-55:i+1:5].copy()))
    days=np.array([r[0] for r in rows])
    y=np.array([r[1] for r in rows])
    xs=np.stack([r[2] for r in rows])
    tr=days<"2026-08-27"
    results=[]
    for name,x in [("movement",xs[:,-1,:4]),("movement_and_current_z",xs[:,-1,[0,1,2,3,10]]),("exact_snapshot",xs[:,-1]),("exact_sequence",xs.reshape(len(xs),-1))]:
        clf=ExtraTreesClassifier(n_estimators=16,min_samples_leaf=15,max_depth=8,random_state=12)
        clf.fit(x[tr],y[tr])
        for label,ids in [("both",~tr)]+[(d,days==d) for d in np.unique(days[~tr])]:
            p=clf.predict_proba(x[ids])[:,1]
            results.append(dict(model=name,test=label,n=ids.sum(),train=tr.sum(),rate=y[ids].mean(),
                auc=roc_auc_score(y[ids],p),brier=brier_score_loss(y[ids],p)))
    pd.DataFrame(results).to_csv(OUT/"gc_sequence.csv",index=False)
if __name__=="__main__":
    run()

