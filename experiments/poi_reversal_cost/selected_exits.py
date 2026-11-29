"""Freeze the same admission, compare midpoint liquidation and the runner variants."""
import numpy as np
import pandas as pd
from .build import OUT,PARENT
from .report import summarize,week_interval
from .controls import trade


def run():
    predictions=pd.read_parquet(OUT/"predictions.parquet")
    marks=pd.read_parquet(OUT/"contact_orders.parquet").query("radius==4")
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    for arm,rows in [("mid",marks[marks.cap>20]),("mid_stop2",marks[marks.cap==2]),
                     ("mid_stop4",marks[marks.cap==4]),("mid_stop8",marks[marks.cap==8])]:
        f=f.merge(rows[["id","pnl","end"]].rename(columns={"pnl":arm,"end":arm+"_end"}),on="id",validate="one_to_one")
    early=pd.read_parquet(OUT/"branches.parquet").query("radius==4 and mode=='turn2'")
    f=f.merge(early[["id","early","early_end"]],on="id",validate="one_to_one")
    calendar=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    rows=[];matched=[];daily_rows=[]
    for model,h in predictions.groupby("model"):
        frame=f.merge(h[["id","prob","expected_lip"]],on="id",validate="one_to_one")
        threshold=frame.loc[frame.split=="train","prob"].quantile(.75)
        room_edges=frame.loc[frame.split=="train","remain"].quantile([.25,.5,.75]).to_numpy()
        for split,g in frame.groupby("split"):
            g=g.sort_values(["signal","id"]).reset_index(drop=True)
            days=sorted(calendar.loc[calendar.split.eq(split),"day"])
            for policy,mask in [("high_probability",g.prob>=threshold),("positive_lip",g.expected_lip>0)]:
                for arm in ("lip","mid_stop2","mid_stop4","mid_stop8","mid","trail","early","common","average","pyramid"):
                    part=g[mask].copy()
                    stat,ledger,daily=summarize(part.assign(pnl=part[arm],end=part[arm+"_end"]),days)
                    units=(2**ledger[arm+"_legs"]-1).sum() if arm in ("average","pyramid") else len(ledger)
                    rows.append(dict(model=model,split=split,policy=policy,arm=arm,ounces=units,**stat))
                    daily_rows.append(daily.reset_index().assign(model=model,policy=policy,arm=arm,split=split))
                if model=="geometry" and policy=="high_probability" and split!="train":
                    ds=pd.Categorical(g.day,categories=days).codes.astype(np.int64)
                    groups=g.groupby([g.day,np.searchsorted(room_edges,g.remain)]).indices.values()
                    flags=mask.to_numpy()
                    clusters=[ix for ix in groups if 0<flags[ix].sum()<len(ix)]
                    for arm in ("mid","mid_stop4","common","average","pyramid"):
                        args=(ds,g.signal.to_numpy(),g[arm+"_end"].to_numpy(),g[arm].to_numpy())
                        obs,_=trade(*args,flags,len(days))
                        rng=np.random.default_rng(804905)
                        samples=[]
                        for _ in range(500):
                            shuffled=flags.copy()
                            for ix in clusters:
                                shuffled[ix]=rng.permutation(flags[ix])
                            samples.append(trade(*args,shuffled,len(days))[0])
                        samples=np.asarray(samples)
                        valid=np.isfinite(obs)&np.isfinite(samples).all(axis=0)
                        delta=pd.Series(obs[valid]-samples[:,valid].mean(axis=0),index=np.asarray(days)[valid])
                        lo,hi,_=week_interval(delta)
                        matched.append(dict(split=split,arm=arm,common_days=valid.sum(),observed=obs[valid].sum(),
                            random=samples[:,valid].sum(axis=1).mean(),delta=delta.sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"selected_exits.csv",index=False)
    pd.concat(daily_rows).to_csv(OUT/"selected_daily.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"selected_exit_controls.csv",index=False)


if __name__=="__main__":
    run()
