"""Paired old/corrected market actions and economics on identical spot days and capital."""
import argparse

import numpy as np
import pandas as pd

from .market import DEST


def run(old_tag,new_tag):
    root=DEST/"hysteresis"
    original=pd.read_csv(root/old_tag/"actor_daily.csv")
    modified=pd.read_csv(root/new_tag/"actor_daily.csv")
    commands0=pd.read_parquet(root/old_tag/"actor_commands.parquet")
    commands1=pd.read_parquet(root/new_tag/"actor_commands.parquet")
    fixed=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    selected=set(fixed.loc[fixed["spot_rt_0"].notna(),"day"])
    summary=[];detailed=[]
    pairs=(("own_source_equity","source_open_equity","source_open_equity"),
           ("same_10000","start_10000","start_10000"),("same_old_source_equity","source_open_equity","sibling_uncorrected_equity"))
    for label,old_anchor,new_anchor in pairs:
        a=original[original.anchor.eq(old_anchor)]
        b=modified[modified.anchor.eq(new_anchor)]
        if b.empty:continue
        keys=["day","week","rt","rule"]
        m=a.merge(b,on=keys,suffixes=("_old","_new"),validate="one_to_one")
        if label!="own_source_equity":np.testing.assert_allclose(m.start_equity_old,m.start_equity_new,atol=1e-6,rtol=0)
        c0=commands0[commands0.anchor.eq(old_anchor)]
        c1=commands1[commands1.anchor.eq(new_anchor)]
        actions=c0.merge(c1,on=keys+["available_ms"],suffixes=("_old","_new"),validate="one_to_one")
        actions["known"]=actions.spot_position_old.notna()&actions.spot_position_new.notna()
        actions["different"]=actions.known & actions.spot_position_old.ne(actions.spot_position_new)
        counts=actions.groupby(keys).agg(compared=("known","sum"),different=("different","sum")).reset_index()
        m=m.merge(counts,on=keys,validate="one_to_one")
        m["delta"]=m.spot_new-m.spot_old
        m["anchor_assumption"]=label
        detailed.append(m)
        for (rule,fee),p in m.groupby(["rule","rt"]):
            for scope,g in (("all20",p),("same16",p[p.day.isin(selected)])):
                q=g.dropna(subset=["delta"])
                summary.append(dict(scope=scope,rule=rule,rt=fee,anchor_assumption=label,available=len(g),joint=len(q),
                    old=q.spot_old.sum(),corrected=q.spot_new.sum(),difference=q.delta.sum(),old_turnover=q.turnover_old.sum(),
                    new_turnover=q.turnover_new.sum(),better_days=q.delta.gt(1e-7).sum(),same_days=q.delta.abs().le(1e-7).sum(),
                    worse_days=q.delta.lt(-1e-7).sum(),new_without_best=q.spot_new.sum()-q.spot_new.max(),
                    different_decisions=g.different.sum(),both_actions_known=g.compared.sum()))
    pd.DataFrame(summary).to_csv(root/new_tag/"comparison_old.csv",index=False)
    pd.concat(detailed,ignore_index=True).to_csv(root/new_tag/"comparison_old_daily.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("old_tag");parser.add_argument("new_tag")
    opt=parser.parse_args()
    run(opt.old_tag,opt.new_tag)
