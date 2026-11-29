"""Recompute every decision under each spot cost, including equity feedback."""
import argparse
from datetime import datetime,timezone
import json
import time
import numpy as np
import pandas as pd
from .legacy import SCRATCH,RESULT
from .legacy_gc import upstream
from .joint import describe


def score(seed,train_cost,until):
    key=f"seed{seed}_oneway{train_cost:g}"
    save=RESULT/key
    if (save/"cost_curve.csv").exists():return
    while not (save/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(25)
    data=upstream()
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    from poi_strategy.replay import run_replay,summarize
    src=SCRATCH/key
    cfg=Config(**json.loads((src/"run_contract.json").read_text())["config"])
    norm=json.loads((src/"normalizer.json").read_text())
    features=data.manifest["feature_names"]
    model=ActionValue(features,range(len(features)),data.manifest["ordered_visit_features"],
        np.asarray(norm["mean"],np.float32),np.asarray(norm["std"],np.float32))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high");model=model.to(device).eval()
    fees=(.10,.15,.18,.20,.21,.22,.225,.23,.235,.24,.25,.275,.30)
    accounts={fee:(cfg.initial_equity,0) for fee in fees}
    w=[];d=[]
    for folder in sorted((src/"weeks").iterdir()):
        if not folder.is_dir():continue
        parent=pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms","position","equity_after"])
        ids=data.time.searchsorted(parent.available_ms.to_numpy())
        assert np.array_equal(data.time[ids],parent.available_ms.to_numpy())
        model.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        e=embeddings(model,data,ids)
        args=tuple(np.asarray(x[ids]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase,data.mechanical_side))
        head=head_arrays(model)
        day=pd.to_datetime(parent.available_ms,unit="ms",utc=True).dt.tz_convert(None).dt.normalize().to_numpy()
        for fee in fees:
            initial,pos=accounts[fee]
            trace,eq,pos=run_replay(e,*args,*head,initial,pos,cfg.initial_equity,cfg.quantity_oz,fee,cfg.max_leverage,cfg.minimum_equity,0)
            accounts[fee]=(eq,pos)
            record=summarize(trace,initial)
            record.update(week=folder.name,test_cost=fee,roundtrip=2*fee,
                different_positions=int((trace[:,1]!=parent.position).sum()),
                max_ref_difference=float(np.max(abs(trace[:,4]-parent.equity_after.to_numpy()))))
            w.append(record)
            df=pd.DataFrame(dict(day=day,net=trace[:,7],orders=(trace[:,1]!=0)&(trace[:,1]!=trace[:,2])))
            d.append(df.groupby("day",as_index=False).sum().assign(test_cost=fee))
    wk=pd.DataFrame(w)
    wk.to_csv(save/"cost_curve_weeks.csv",index=False)
    daily=pd.concat(d,ignore_index=True)
    daily.to_parquet(save/"cost_curve_days.parquet",index=False)
    full=pd.read_csv(save/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").week.tolist()
    stats=[]
    for fee,x in wk.groupby("test_cost"):
        y=x[x.week.isin(full)]
        days=daily[daily.test_cost.eq(fee)].set_index("day")
        joint=describe(days)[0]
        stats.append(dict(test_cost=fee,roundtrip=2*fee,all_pnl=x.net_pnl.sum(),full_weeks=len(y),
            full_week_median=y.net_pnl.median(),full_weeks_positive=(y.net_pnl>0).sum(),
            week_min=y.net_pnl.min(),orders=x.entries.sum(),turnover=x.turnover_fills.sum(),
            fees=x.cost.sum(),changed_positions=x.different_positions.sum(),
            all_dates=len(days),two_and_green_days=joint["two_and_green"],two_known_days=joint["two_known_days"],
            without_best3_days=joint["net_wo_best3"],max_ref_equity_difference=x.max_ref_difference.max()))
    pd.DataFrame(stats).to_csv(save/"cost_curve.csv",index=False)
    print(key,"cost curve complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--costs",type=float,nargs="+",default=[.10,.225,.25,.20])
    a=p.parse_args()
    for fee in a.costs:score(31,fee,datetime.fromisoformat(a.until))
