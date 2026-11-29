"""Change player identities while preserving every chosen active day, regime switch and waiting spell."""
from itertools import permutations
import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_strategy_allocation import PLAYERS,account


def run():
    folder=DEST/"strategy_allocation"
    public=pd.read_csv(folder/"choices.csv",parse_dates=["day"])
    actual=pd.read_parquet(folder/"daily.parquet")
    reference=actual[actual.rule=="WAIT"].sort_values("day")
    dates=pd.DatetimeIndex(reference.day)
    tape=[]
    for k in PLAYERS:
        tape.append(pd.read_parquet(DEST/k/"strict_publication_management_trace.parquet"))
    base=tape[0]
    day_idx=dates.searchsorted(pd.to_datetime(base.day))
    actions=np.stack([t.position.to_numpy(np.int8) for t in tape]+[np.zeros(len(base),np.int8)])
    args=base.fill_bid.to_numpy(),base.fill_ask.to_numpy(),day_idx,reference.spell_start.to_numpy(),reference.spell_end.to_numpy()
    ref=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    expected=pd.DatetimeIndex(ref.loc[ref.model=="enriched_adaptive","day"].unique()).sort_values()
    expected=expected[(expected>=dates[0])&(expected<=dates[-1])]
    rows=[]
    for label in ("daily_40","weekly_8"):
        plan=public[public.rule==label].set_index("day").choice.reindex(dates).map({k:i for i,k in enumerate([*PLAYERS,"WAIT"])})
        variants={f"perm_{''.join(map(str,p))}":[*p,4] for p in permutations(range(4))}
        variants.update({f"constant_{k}":[k]*4+[4] for k in range(4)})
        nets=[];counts=[]
        for name,mapping in variants.items():
            code=np.asarray(mapping)[plan.to_numpy(int)]
            chosen=actions[code[day_idx],np.arange(len(base))]
            cash,opens,_,_=account(chosen,*args)
            nets.append(pd.Series(cash,index=dates,name=name))
            counts.append(pd.Series(opens,index=dates,name=name))
        panels=pd.concat(nets,axis=1).reindex(expected)
        opens=pd.concat(counts,axis=1).reindex(expected)
        orig=actual[actual.rule==label].set_index("day").net.reindex(expected)
        assert np.allclose(orig,panels.perm_0123,equal_nan=True,atol=1e-6)
        for part,left,right in (("all","2025-10-01","2026-09-10"),("pre","2025-10-01","2026-03-31"),
                ("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
            p=panels.loc[left:right]
            common=p.notna().all(axis=1)
            p=p.where(common,axis=0)
            fixed=opens.loc[p.index].where(common,axis=0)
            groups=p.groupby(p.index.to_period("W"))
            w=groups.sum().where(groups.count().eq(groups.size(),axis=0)).dropna()
            for name in p:
                rows.append(dict(period=part,selector=label,assignment=name,expected_days=len(p),days=common.sum(),
                    active_days=(fixed[name]>0).sum(),over_two=(fixed[name]>=2).sum(),orders=fixed[name].sum(),
                    net=p[name].sum(min_count=1),median_day=p[name].median(),without_best3=p[name].sum(min_count=1)-p[name].nlargest(3).sum(),
                    comparable_weeks=len(w),median_week=w[name].median() if len(w) else np.nan,
                    green_weeks=(w[name]>0).sum(),worst_day=p[name].min()))
    pd.DataFrame(rows).to_csv(folder/"assignment_controls.csv",index=False)


if __name__=="__main__":
    run()
