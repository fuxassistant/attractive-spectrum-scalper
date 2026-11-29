"""Is the Q margin more selective than matching turnover by a slower periodic decision clock?"""
import argparse
from datetime import datetime,timezone
import json
import time

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay


def run(training,seed,until):
    key=f"seed{seed}_oneway{training:g}"
    target=RESULT/key
    if (target/"cadence_scores.csv").exists():
        return
    while not (target/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:
            return
        time.sleep(25)
    data=upstream()
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    root=SCRATCH/key
    cfg=Config(**json.loads((root/"run_contract.json").read_text())["config"])
    norm=json.loads((root/"normalizer.json").read_text())
    features=data.manifest["feature_names"]
    model=ActionValue(features,range(len(features)),data.manifest["ordered_visit_features"],
        np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    model=model.to(device).eval()
    variants=[(n,phase) for n in (1,2,3,4,6,9) for phase in range(n)]
    keys={"parent":(0.,1,0),"margin1":(1.,1,0)}
    keys.update({f"every{n}_phase{phase}":(0.,n,phase) for n,phase in variants if n>1})
    states={k:(cfg.initial_equity,0) for k in keys}
    weekly=pd.read_csv(target/"weekly_results.csv").query("policy=='enriched_adaptive'").sort_values("start_ms")
    rows=[]
    cost=.225
    for w in weekly.itertuples():
        folder=root/"weeks"/w.week
        trace=pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms"])
        ix=data.time.searchsorted(trace.available_ms.to_numpy())
        assert np.array_equal(data.time[ix],trace.available_ms.to_numpy())
        model.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        e=embeddings(model,data,ix)
        head=head_arrays(model)
        args=tuple(np.asarray(a[ix]) for a in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
        raw_grid=np.asarray(data.time[ix])//180000
        day=pd.to_datetime(data.time[ix],unit="ms").normalize()
        for k,(margin,n,phase) in keys.items():
            start,pos=states[k]
            eq,pos,net,opens,qty,_=replay(e,*args,*head,start,pos,cfg.initial_equity,cost,cfg.minimum_equity,
                cfg.max_leverage,cfg.reward_scale,margin,False,raw_grid%n==phase)
            states[k]=eq,pos
            d=pd.DataFrame(dict(day=day,net=net,opens=opens,qty=qty)).groupby("day").sum()
            rows.extend(dict(day=date,week=w.week,full=w.full_calendar_week,policy=k,n=n,phase=phase,
                             net=g.net,opens=g.opens,qty=g.qty) for date,g in d.iterrows())
    df=pd.DataFrame(rows)
    df.to_parquet(target/"cadence_days.parquet",index=False)
    out=[]
    for k,g in df.groupby("policy"):
        for split,left,right in (("all","2025-01-01","2026-09-10"),("2025","2025-01-01","2025-12-31"),
                                 ("2026","2026-01-01","2026-09-10")):
            z=g[g.day.between(left,right)]
            q=z[z.full].groupby("week").net
            w=q.sum()
            w=w[q.size().eq(g.groupby("week").size().reindex(w.index))]
            out.append(dict(policy=k,period=split,n=int(g.n.iloc[0]),phase=int(g.phase.iloc[0]),
                all_net=z.net.sum(),median=w.median(),weeks=len(w),green_weeks=(w>0).sum(),
                orders=z.opens.sum(),turnover=z.qty.sum(),two_or_more=(z.opens>=2).sum(),
                worst_week=w.min(),worst_day=z.net.min(),without_best3=z.net.sum()-z.net.nlargest(3).sum()))
    summary=pd.DataFrame(out)
    summary.to_csv(target/"cadence_scores.csv",index=False)
    # The turnover-matching clock and phase are selected only by turnover on
    # 2025, never by returns. Evaluate the unchanged choice on the next year.
    early=summary[summary.period=="2025"]
    n0=early.loc[early.policy=="margin1","turnover"].iloc[0]
    fixed=early[early.n>1].copy()
    fixed["distance"]=(fixed.turnover-n0).abs()
    pick=fixed.sort_values(["distance","policy"]).iloc[0].policy
    summary[summary.policy.isin(["margin1","parent",pick])].assign(
        matched_clock=pick,turnover_match_period="2025").to_csv(target/"cadence_matched.csv",index=False)
    print(key,"cadence control",pick,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    a=p.parse_args()
    for seed in (31,73):
        for c in (.1,.225):
            run(c,seed,datetime.fromisoformat(a.until))
