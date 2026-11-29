"""Test whether the current corridor width accounts for apparent volatility information."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_range_ssl.data import CHANNELS, OUT as BASE
from experiments.poi_route_risk.prepare import CACHE
from experiments.poi_selfcrit_90.scores import day_interval
from .trees import START, END

OUT=Path("research_results/poi_atlas/base")


def main():
    origins=pd.read_parquet(BASE/"origins.parquet")
    ds=np.load(BASE/"visits.npz")
    x=ds["X"]
    s=origins.scale.to_numpy()[:,None]
    window=origins.date.ge(START)&origins.date.lt(END)
    train=origins.split.eq("train")
    absolute=np.full(len(origins),-1)
    for date,rows in origins[train|window].groupby("date"):
        day=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","seg","bid","ask"])
        t=day.t.to_numpy(); seg=day.seg.to_numpy()
        mid=(day.bid.to_numpy()+day.ask.to_numpy())*.5
        for r in rows.itertuples():
            k=t.searchsorted(r.visit_ns)
            if k+300<len(t)-1 and np.all(seg[k:k+301]==r.seg):
                absolute[r.Index]=int(mid[k+1:k+301].max()-mid[k]>=1.-1e-8)
    compressed=ds["events"][:,2]
    hit=ds["levels"][:,1,1]
    targets={"width_at_5m":np.where(compressed>=0,compressed==0,-1),
             "touch_1S_up":np.where(hit>=0,hit>=2,-1),"touch_1USD_up":absolute}
    sd=x[:,:,CHANNELS.index("sd300")]; path=x[:,:,CHANNELS.index("path")]
    families={"width":s, "sd_over_S":sd, "absolute_sd":sd*s, "path_over_S":path, "absolute_path":path*s,
              "width_abs_sd":np.column_stack([s,sd*s]),"width_abs_path":np.column_stack([s,path*s])}
    metrics=[]
    for label,y in targets.items():
        tr=train&(y>=0); ev=window&(y>=0)
        prior=np.mean(y[tr])
        losses={"prior":(y[ev]-prior)**2}
        for name,X in families.items():
            model=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=32,
                l2_regularization=2,early_stopping=False,random_state=311)
            model.fit(X[tr],y[tr]);p=model.predict_proba(X[ev])[:,1]
            losses[name]=(p-y[ev])**2
        for name,loss in losses.items():
            delta=loss-losses["width"]
            lo,hi=day_interval(delta,origins.loc[ev,"date"])
            metrics.append(dict(target=label,inputs=name,n_train=tr.sum(),n_audit=ev.sum(),
                event_rate=y[ev].mean(),brier=loss.mean(),delta_prior=(loss-losses["prior"]).mean(),
                delta_width=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(metrics).to_csv(OUT/"scale_ablation.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(3):
        main()
