"""How much of the result can two observable coordinates reproduce?"""
import numpy as np
import pandas as pd
from experiments.session_poi_profile.study import ridge
from .build import OUT,PARENT
from .report import summarize


def run():
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'").reset_index(drop=True)
    c=pd.read_parquet(OUT/"contact_orders.parquet").query("radius==4")
    for name,cap in [("mid",np.inf),("mid_stop4",4)]:
        r=c[c.cap.eq(cap)]
        f=f.merge(r[["id","pnl","end"]].rename(columns={"pnl":name,"end":name+"_end"}),on="id",validate="one_to_one")
    train=f.split.eq("train")
    scores={"distance_time":ridge(f[["remain","minutes"]],f.returns,train).clip(0,1),
            "distance_sqrt_time":(-f.remain/np.sqrt(f.minutes.clip(lower=.001))).to_numpy()}
    dates=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    rows=[]
    for name,s in scores.items():
        cutoff=np.quantile(s[train],.75)
        for split,g in f.groupby("split"):
            chosen=g[s[g.index]>=cutoff]
            for arm in ("mid","mid_stop4","lip"):
                stat,_,_=summarize(chosen.assign(pnl=chosen[arm],end=chosen[arm+"_end"]),dates.loc[dates.split==split,"day"])
                rows.append(dict(model=name,split=split,arm=arm,rate=chosen.returns.mean(),**stat))
    pd.DataFrame(rows).to_csv(OUT/"time_distance.csv",index=False)


if __name__=="__main__":
    run()
