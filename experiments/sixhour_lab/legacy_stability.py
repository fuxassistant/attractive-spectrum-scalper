"""Attribute M1 marked rewards to their realization dates and check concentration."""
import argparse
from datetime import datetime,timezone
import time
import numpy as np
import pandas as pd
from .legacy import SCRATCH,RESULT
from .joint import describe
from .synthesis import pairs


def summarize(seed,cost,until):
    name=f"seed{seed}_oneway{cost:g}"
    target=RESULT/name
    if (target/"stability.csv").exists():return
    while not (target/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(25)
    root=SCRATCH/name/"weeks"
    col=["available_ms","fill_ms","mark_ms","position","previous_position","net_delta","equity_before","equity_after","fees"]
    rows=[];daily=[];curves={}
    models=("enriched_adaptive","enriched_frozen","core_frozen","adaptive_stress","always_flat","always_long","always_short","bb_mechanical")
    for model in models:
        f=pd.concat([pd.read_parquet(p,columns=col) for p in sorted(root.glob("*/"+model+"_decisions.parquet"))],ignore_index=True)
        assert f.available_ms.is_monotonic_increasing
        # Reward belongs to its next marked state. Execution turnover belongs to fill time.
        date=lambda s:pd.to_datetime(s,unit="ms",utc=True).dt.tz_convert(None).dt.normalize()
        source=date(f.available_ms); mark=date(f.mark_ms);fill=date(f.fill_ms)
        calendar=sorted(set(source)|set(mark))
        day=f.net_delta.groupby(mark).sum().reindex(calendar,fill_value=0.)
        opens=(f.position.ne(0)&f.position.ne(f.previous_position)).groupby(fill).sum().reindex(calendar,fill_value=0)
        tr=f.position.ne(f.previous_position)
        d=pd.DataFrame(dict(net=day,orders=opens))
        curves[model]=day
        daily.append(d.rename_axis("day").reset_index().assign(model=model))
        for tag,a,b in (("all","2025-01-01","2026-09-30"),("2025","2025-01-01","2025-12-31"),
            ("2026","2026-01-01","2026-09-30"),("paired_native","2025-10-01","2026-09-10")):
            part=d.loc[a:b]
            if part.empty:continue
            stats=describe(part)[0]
            top=part.net.nlargest(3)
            positive=part.loc[part.net>0,"net"].sum()
            rows.append(dict(model=model,split=tag,net=part.net.sum(),median_day=part.net.median(),
                best_day=part.net.max(),worst_day=part.net.min(),best3_sum=top.sum(),best3_share_positive=top.sum()/positive if positive>0 else 0.,
                mark_across_day_nonzero=int((source.ne(mark)&(f.net_delta.abs()>1e-7)).sum()),
                fill_across_day_orders=int((source.ne(fill)&tr).sum()),max_account_identity_error=(f.equity_after-f.equity_before-f.net_delta).abs().max(),
                **stats))
    pd.concat(daily).to_parquet(target/"realized_days.parquet",index=False)
    pd.DataFrame(rows).to_csv(target/"stability.csv",index=False)
    shared=pd.DataFrame(curves)
    comps=[]
    for a in ("enriched_adaptive","enriched_frozen","core_frozen","adaptive_stress"):
        for b in ("always_flat","always_long","enriched_frozen"):
            if a!=b:comps.append(pairs(shared,a,b,"all"))
    pd.DataFrame([x for x in comps if x]).to_csv(target/"paired_policy_weeks.csv",index=False)
    print(name,"stability complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--until",required=True)
    p.add_argument("--costs",nargs="+",type=float,default=[.1,.225,.25,.2]);p.add_argument("--seeds",nargs="+",type=int,default=[31,73,151])
    a=p.parse_args()
    for seed in a.seeds:
        for cost in a.costs:summarize(seed,cost,datetime.fromisoformat(a.until))
