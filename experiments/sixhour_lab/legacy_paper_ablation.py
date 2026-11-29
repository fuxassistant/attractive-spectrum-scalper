"""Test whether the fitted policy depends on actual, recent settled shadow-trade outcomes."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay


def transforms(data,indices,means):
    x = np.array(data.X[indices],copy=True)
    yield "original",x,0
    names = data.manifest["feature_names"]
    pairs = [[list(map(names.index,fields)) for fields in pair]
             for name,pair in data.manifest["ordered_visit_features"].items() if name.startswith("paper_")]
    cols = [c for pair in pairs for token in pair for c in token if names[c].endswith(("_payout_atr","_adverse_atr"))]
    central = x.copy()
    central[:,cols] = np.where(np.isfinite(x[:,cols]),means[cols],np.nan)
    yield "train_mean_cash_and_adverse",central,int(np.any(np.isfinite(x[:,cols]),axis=1).sum())
    dated = x.copy()
    t = data.time[indices]
    target = t-7*86400000
    before = data.time.searchsorted(target,"right")-1
    safe = np.maximum(before,0)
    mask = (before>=0)&(target-data.time[safe]<=180000)&(data.phase[safe]==data.phase[indices])
    assert (data.time[safe[mask]]<t[mask]).all()
    old = data.X[np.ix_(safe,cols)]
    joined = mask[:,None]&np.isfinite(x[:,cols])&np.isfinite(old)
    dated[:,cols] = np.where(joined,old,x[:,cols])
    yield "prior_week_cash_and_adverse",dated,int(joined.any(1).sum())
    swapped = x.copy()
    visited = np.zeros(len(x),bool)
    for left,right in pairs:
        complete = np.isfinite(x[:,left+right]).all(1)
        visited |= complete
        rows = np.flatnonzero(complete)
        swapped[np.ix_(rows,left)] = x[np.ix_(rows,right)]
        swapped[np.ix_(rows,right)] = x[np.ix_(rows,left)]
    yield "swap_two_completed_mechanical_trades",swapped,int(visited.sum())


def run(key):
    import torch
    data = upstream(key)
    from poi_strategy.learner import ActionValue, embeddings, head_arrays
    src, out = SCRATCH/key, RESULT/key
    norm = json.loads((src/"normalizer.json").read_text())
    means = np.array(norm["mean"],np.float32)
    names = data.manifest["feature_names"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    net = ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      means,np.array(norm["std"],np.float32)).to(device).eval()
    states, records = {}, []
    full = set(pd.read_csv(out/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").week)
    for folder in sorted((src/"weeks").iterdir()):
        ref=pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms","position","equity_after"])
        t=ref.available_ms.to_numpy()
        idx=data.time.searchsorted(t)
        assert np.array_equal(data.time[idx],t)
        net.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        head=head_arrays(net)
        series=tuple(z[idx] for z in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
        days=pd.to_datetime(t,unit="ms").normalize()
        baseline={}
        for name,x,changed in transforms(data,idx,means):
            enc=embeddings(net,SimpleNamespace(X=x),np.arange(len(x)))
            for margin in (0.,1.):
                k=(name,margin)
                eq,pos=states.get(k,(10000.,0))
                end,p,cash,orders,qty,actions=replay(enc,*series,*head,eq,pos,10000.,.225,100.,2.,10000.,margin,False)
                states[k]=end,p
                if name=="original":
                    baseline[margin]=actions
                    if margin==0.:
                        assert np.array_equal(actions,ref.position) and abs(end-ref.equity_after.iloc[-1])<1e-5
                d=pd.DataFrame(dict(day=days,net=cash,orders=orders,qty=qty,
                                    different=actions!=baseline[margin])).groupby("day").sum().reset_index()
                records.append(d.assign(mode=name,margin=margin,week=folder.name,full=folder.name in full,
                                        weekly_supported_rows=changed))
    df=pd.concat(records,ignore_index=True)
    df.to_parquet(out/"paper_ablation_days.parquet",index=False)
    stats=[]
    for (name,k),g in df.groupby(["mode","margin"]):
        w=g[g.full].groupby("week").net.sum()
        stats.append(dict(mode=name,margin=k,weekly_median=w.median(),green_weeks=(w>0).sum(),total=g.net.sum(),
            without_best3=g.net.sum()-g.net.nlargest(3).sum(),worst_day=g.net.min(),orders=g.orders.sum(),
            days_2=(g.orders>=2).sum(),different=g.different.sum(),touched=g.groupby("week").weekly_supported_rows.first().sum()))
    result=pd.DataFrame(stats)
    result.to_csv(out/"paper_ablation.csv",index=False)
    print(key,result.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--key",default="paperhistory_seed31_oneway0.225")
    run(p.parse_args().key)
