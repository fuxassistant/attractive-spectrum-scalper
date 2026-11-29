"""Separate stale market content from the visible publication-age input on the same decisions."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay


def panels(current, previous, ages):
    old_age = current.copy()
    old_age[:, ages] = previous[:, ages]
    old_values = previous.copy()
    old_values[:, ages] = current[:, ages]
    return dict(archive=current, previous=previous, only_age=old_age, only_values_coverage=old_values)


def run(key, tape):
    import torch
    data = upstream(key)
    from poi_strategy.learner import ActionValue, embeddings, head_arrays
    src, out = SCRATCH/key, RESULT/key
    names = data.manifest["feature_names"]
    cols = list(tape.columns[1:])
    ext = [names.index(n) for n in cols]
    ages = [i for i,n in enumerate(cols) if n.endswith("_age_minutes")]
    assert len(ages) == 4
    norm = json.loads((src/"normalizer.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    net = ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    states = {}
    ledgers = []
    full = set(pd.read_csv(out/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").week)
    counts = np.zeros((len(cols),5),dtype=np.int64)
    for folder in sorted((src/"weeks").iterdir()):
        ref = pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms"])
        t = ref.available_ms.to_numpy()
        ix, other = data.time.searchsorted(t), tape.available_ms.searchsorted(t)
        assert np.array_equal(tape.available_ms.to_numpy()[other],t)
        x = np.array(data.X[ix],copy=True)
        fresh = x[:,ext].copy()
        old = tape.iloc[other,1:].to_numpy(np.float32)
        finite, lagged = np.isfinite(fresh), np.isfinite(old)
        counts += np.array([finite.sum(0), lagged.sum(0), (finite & ~lagged).sum(0),
                            (~finite & lagged).sum(0), (~np.isclose(fresh,old,equal_nan=True)).sum(0)]).T
        net.load_state_dict(torch.load(folder/"adaptive.pt",map_location=device,weights_only=True))
        head = head_arrays(net)
        args = tuple(z[ix] for z in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
        days = pd.to_datetime(t,unit="ms").normalize()
        for label, values in panels(fresh,old,ages).items():
            x[:,ext] = values
            encoded = embeddings(net,SimpleNamespace(X=x),np.arange(len(x)))
            for margin in (0.,1.):
                k = (label,margin)
                equity,pos = states.get(k,(10000.,0))
                end,p,cash,entries,qty,_ = replay(encoded,*args,*head,equity,pos,10000.,.225,100.,2.,10000.,margin,False)
                states[k] = end,p
                d = pd.DataFrame(dict(date=days,net=cash,entries=entries,qty=qty)).groupby("date").sum().reset_index()
                ledgers.append(d.assign(arm=label,margin=margin,week=folder.name))
    d = pd.concat(ledgers,ignore_index=True)
    d.to_parquet(out/"publication_channels_days.parquet",index=False)
    field_counts = pd.DataFrame(counts,columns=["archive_known","previous_known","lost","gained","different"])
    field_counts.insert(0,"field",cols)
    field_counts.to_csv(out/"publication_feature_changes.csv",index=False)
    stats = []
    for (arm,margin),g in d.groupby(["arm","margin"]):
        w = g[g.week.isin(full)].groupby("week").net.sum()
        stats.append(dict(arm=arm,margin=margin,weekly_median=w.median(),total=g.net.sum(),
                          positive_weeks=(w>0).sum(),entries=g.entries.sum(),days_2=(g.entries>=2).sum(),
                          worst_day=g.net.min(),without_best3=g.net.sum()-g.net.nlargest(3).sum()))
    stats = pd.DataFrame(stats)
    official = pd.read_csv(out/"publication_clock.csv")
    for row in official.itertuples():
        ref_label = "archive" if row.clock=="archived" else "previous"
        actual = stats[(stats.margin==row.margin)&(stats.arm==ref_label)].iloc[0]
        assert abs(actual.total-row.total)<1e-5 and abs(actual.weekly_median-row.median)<1e-5
    stats.to_csv(out/"publication_channels.csv",index=False)
    print(key,stats.to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys",nargs="+",default=["seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225"])
    args = parser.parse_args()
    foreign = pd.read_parquet(RESULT/"external_release_delay.parquet")
    for key in args.keys:
        run(key,foreign)
