"""Verify historical CPU equivalence for all already published spot policy settings."""
import numpy as np
import pandas as pd

from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .market import DEST


def run():
    rows=[]
    for cost in (.1,.225):
        root=DEST/"hysteresis"/f"seed31_oneway{cost:g}"
        saved=pd.read_parquet(root/"actor_commands.parquet")
        daily=pd.read_csv(root/"actor_daily.csv")
        for data,cfg,week,g,ids,emb,head in weekly_context(cost,training_encoder=True):
            for day,p in g.groupby("day"):
                ix=ids[p.index]
                tape=p[BOOK_FIELDS].to_numpy(float)
                commands=saved[saved.day.eq(day)]
                for r in daily[daily.day.eq(day)].itertuples():
                    penalty={"unmodified":-1.,"fixed_0225":.225,"current_halfspread":0.}[r.rule]
                    cash,turn,_,_,_,_,act=run_native(emb[p.index],tape,data.eligible[ix],data.phase[ix],
                        data.fill_contiguous[ix],*head,r.start_equity,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,r.rt,penalty)
                    q=commands[commands.anchor.eq(r.anchor)&commands.rt.eq(r.rt)&commands.rule.eq(r.rule)].sort_values("available_ms")
                    assert len(q)==len(p)
                    prior=q.spot_position.fillna(9).to_numpy(np.int8)
                    rows.append(dict(cost=cost,week=week,day=day,anchor=r.anchor,rt=r.rt,rule=r.rule,changed_ticks=(prior!=act).sum(),
                        compared=len(prior),old_cash=r.spot,cuda_cash=cash,different_support=np.isnan(cash)!=np.isnan(r.spot),
                        turnover_difference=turn-r.turnover))
    pd.DataFrame(rows).to_csv(DEST/"native_numerical_reconciliation.csv",index=False)


if __name__=="__main__":run()
