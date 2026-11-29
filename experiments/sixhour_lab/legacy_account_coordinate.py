"""Reprice the head at fixed NAV or at morning/week-open NAV while trading one ounce."""
import argparse
import json

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay


def run(key):
    import torch
    data = upstream(key)
    initial, cost = 10000., .225
    root, out = SCRATCH/key, RESULT/key
    if key.startswith("early2022"):
        from .legacy_early import recalibrate
        recalibrate(data,pd.Timestamp("2022-01-03",tz="UTC").value//1000000)
    from poi_strategy.learner import ActionValue, embeddings, head_arrays
    names = data.manifest["feature_names"]
    norm = json.loads((root/"normalizer.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    net = ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    modes = ("actual","day_open","week_open","reference10000","reference7000","reference15000")
    states = {(m,k):(initial,0) for m in modes for k in (0.,1.)}
    records = []
    if key.startswith("early2022"):
        full = set(p.name for p in (root/"weeks").iterdir())
    else:
        full = set(pd.read_csv(out/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").week)
    for folder in sorted((root/"weeks").iterdir()):
        ref = pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms"])
        t = ref.available_ms.to_numpy()
        ix = data.time.searchsorted(t)
        assert np.array_equal(t,data.time[ix])
        net.load_state_dict(torch.load(folder/"adaptive.pt",map_location=device,weights_only=True))
        encoded = embeddings(net,data,ix)
        head = head_arrays(net)
        path = tuple(a[ix] for a in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
        days = pd.to_datetime(t,unit="ms").normalize()
        previous_week = {k:v[0] for k,v in states.items()}
        for day in days.unique():
            mask = np.flatnonzero(days==day)
            args = tuple(a[mask] for a in path)
            baseline = {}
            for mode in modes:
                for margin in (0.,1.):
                    arm = mode,margin
                    wealth, pos = states[arm]
                    if mode=="actual":
                        anchor = 0.
                    elif mode=="week_open":
                        anchor = previous_week[arm]
                    elif mode=="day_open":
                        anchor = wealth
                    else:
                        anchor = float(mode.removeprefix("reference"))
                    end,p,cash,opens,qty,actions = replay(encoded[mask],*args,*head,wealth,pos,initial,
                        cost,100.,2.,10000.,margin,False,None,False,anchor)
                    states[arm] = end,p
                    if mode=="actual":
                        baseline[margin] = actions
                    records.append(dict(day=day,week=folder.name,full=folder.name in full,mode=mode,
                        margin=margin,net=cash.sum(),entries=opens.sum(),turnover=qty.sum(),
                        steps=len(actions),different_positions=(baseline[margin]!=actions).sum(),
                        actual_open=wealth,head_anchor=anchor))
    d = pd.DataFrame(records)
    d.to_parquet(out/"capital_coordinate_days.parquet",index=False)
    results = []
    for (mode,margin),g in d.groupby(["mode","margin"]):
        weeks = g[g.full].groupby("week").net.sum()
        results.append(dict(mode=mode,margin=margin,full_weeks=len(weeks),week_median=weeks.median(),
            green_weeks=(weeks>0).sum(),total=g.net.sum(),orders=g.entries.sum(),two=(g.entries>=2).sum(),
            worst_day=g.net.min(),without_best3=g.net.sum()-g.net.nlargest(3).sum(),
            position_differences=g.different_positions.sum(),steps=g.steps.sum()))
    stats = pd.DataFrame(results)
    if (out/"turnover_scores.csv").is_file():
        check = pd.read_csv(out/"turnover_scores.csv").query("fee==0.225 and split=='all'")
        for row in stats.query("mode=='actual'").itertuples():
            reference = check[check.arm==("parent" if row.margin==0. else "all_1")].iloc[0]
            assert abs(row.total-reference.total)<1e-5
    if key.startswith("early2022"):
        earlier = pd.read_csv(out/"scores.csv").query("period=='all'")
        for row in stats.query("mode=='actual'").itertuples():
            reference = earlier[earlier.policy==("rt045_parent" if row.margin==0. else "rt045_margin1")].iloc[0]
            assert abs(row.total-reference.total)<1e-5
    stats.to_csv(out/"capital_coordinate.csv",index=False)
    print(key,stats.query("margin==1").to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys",nargs="+",default=["seed31_oneway0.225","correctday_seed31_oneway0.225","seed31_oneway0.1"])
    for key in p.parse_args().keys:
        run(key)
