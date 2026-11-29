"""Carry native equity across all consecutive observed days, censoring unsupported ends."""
import argparse

import numpy as np
import pandas as pd

from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .market import DEST
from .threshold_audit import med_bounds


def run(cost,seed=31,source_dir=None,cache_dir=None,tag=None,training_encoder=False):
    root=DEST/"hysteresis"/(tag or f"seed{seed}_oneway{cost:g}")
    state={};records=[]
    for data,config,week,g,ids,emb,head in weekly_context(cost,seed,source_dir=source_dir,cache_dir=cache_dir,training_encoder=training_encoder):
        for day,p in g.groupby("day"):
            ix=ids[p.index]
            spell="2026-07-27" if day<"2026-08-31" else "2026-08-31"
            args=(emb[p.index],p[BOOK_FIELDS].to_numpy(float),data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],*head)
            for label,first_anchor in (("source_spell_open_equity",p.equity_before.iloc[0]),("spell_start_10000",config.initial_equity)):
                for rule,k in (("unmodified",-1.),("fixed_0225",.225),("current_halfspread",0.)):
                    for fee in (0.,.25,.5):
                        key=(spell,label,rule,fee)
                        before=state.get(key,first_anchor)
                        pnl=np.nan;turns=entries=stale=0
                        if np.isfinite(before):
                            pnl,turns,entries,stale,_,_,_=run_native(*args,float(before),config.initial_equity,
                                config.minimum_equity,config.max_leverage,fee,k)
                        after=before+pnl
                        state[key]=after
                        records.append(dict(week=week,day=day,spell=spell,anchor=label,rule=rule,rt=fee,
                            start_equity=before,end_equity=after,spot=pnl,turnover=turns,entries=entries,stale=stale))
    d=pd.DataFrame(records)
    d.to_csv(root/"continuous_daily.csv",index=False)
    result=[]
    for (anchor,rule,fee),g in d.groupby(["anchor","rule","rt"]):
        q=g.dropna(subset=["spot"])
        w=q.groupby("week").spot.agg(["size","sum"])
        known=w.loc[w["size"].eq(5),"sum"]
        low,high=med_bounds(known,4)
        result.append(dict(anchor=anchor,rule=rule,rt=fee,known_days=len(q),sum_known=q.spot.sum(),
            full=g.spot.sum(min_count=len(g)),best=q.spot.max(),without_best=q.spot.sum()-q.spot.max(),
            positive_days=q.spot.gt(1e-7).sum(),turnover=q.turnover.sum(),full_weeks=len(known),
            median_known_weeks=known.median(),calendar_median_low=low,calendar_median_high=high))
    pd.DataFrame(result).to_csv(root/"continuous_stats.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cost",type=float)
    parser.add_argument("--seed",type=int,default=31)
    parser.add_argument("--source-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--tag")
    parser.add_argument("--training-encoder",action="store_true")
    args=parser.parse_args()
    run(args.cost,args.seed,args.source_dir,args.cache_dir,args.tag,args.training_encoder)
