"""Does agreement across two frozen weekly fits identify better trades?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "research_results/gc_weekly_sequence_20261124"
sys.path.insert(0, str(RUN / "action_gradient"))
from assess import free_queue, order_book, source


def block_interval(weekly, seed=1107):
    """Four-week moving block bootstrap of sums (not an individual trade CI)."""
    rng = np.random.default_rng(seed)
    n = len(weekly)
    starts = rng.integers(0, n-3, size=(4000, (n+3)//4))
    rows = (starts[:, :, None] + np.arange(4)).reshape(len(starts), -1)[:, :n]
    return np.quantile(weekly[rows].sum(axis=1), [.025, .975]).tolist()


def main():
    directory = ROOT / "research_results/trader_learning_study/consensus"
    directory.mkdir(parents=True, exist_ok=True)
    book = order_book()
    a = source("direct50", book).action50.to_numpy(dtype=np.int8)
    b = source("direct50_seed2", book).action50.to_numpy(dtype=np.int8)
    keep = (a != 0) & (a == b)
    week, names = pd.factorize(book.week, sort=True)
    ns, close = book.signal_ns.to_numpy(), book.exit_ns.to_numpy()
    cash = np.where(a == 1, book.follow, book.opp)

    def simulate(allow):
        held = free_queue(ns, close, a * allow)
        known = held & np.isfinite(cash)
        weekly = np.bincount(week[known], cash[known], minlength=len(names))
        return weekly, dict(requests=int(allow.sum()), admitted=int(held.sum()),
                            observed=int(known.sum()), unknown=int((held & ~known).sum()),
                            known_net=float(weekly.sum()))

    baseline, base_summary = simulate(a != 0)
    filtered, consensus_summary = simulate(keep)
    candidates = book.loc[a != 0].assign(direction=a[a != 0])
    strata = candidates.groupby(["date", "session_bucket", "family", "scale", "direction"],
                                dropna=False).groups.values()
    invariant = np.zeros(len(book), dtype=bool)
    varying = []
    for group in strata:
        ids = group.to_numpy()
        k = keep[ids].sum()
        if k == len(ids):
            invariant[ids] = True
        elif k > 0:
            varying.append((ids, k))
    assert invariant.sum() + sum(k for _, k in varying) == keep.sum()
    rng = np.random.default_rng(713)
    draws, stats = [], []
    for _ in range(400):
        mask = invariant.copy()
        for ids, k in varying:
            mask[rng.choice(ids, size=k, replace=False)] = True
        values, counters = simulate(mask)
        draws.append(values)
        stats.append(counters)
    draws = np.asarray(draws)
    null = draws.mean(axis=0)
    frame = pd.DataFrame(dict(week=names, baseline=baseline, consensus=filtered, null_mean=null))
    frame.to_csv(directory / "weekly.csv", index=False)
    summary = pd.DataFrame([base_summary, consensus_summary, pd.DataFrame(stats).mean().to_dict()],
                           index=["first_seed", "same_action", "matched_random_mean"])
    summary.to_csv(directory / "accounts.csv")
    import json
    delta = filtered - null
    results = dict(weeks=len(names), null_draws=len(draws), variable_strata=len(varying),
                   kept_in_variable_strata=int(sum(k for _, k in varying)),
                   unchanged_requests=int(invariant.sum()), delta=float(delta.sum()),
                   delta_interval=block_interval(delta),
                   permutation_p_ge=(1 + int((draws.sum(axis=1) >= filtered.sum()).sum())) / (len(draws) + 1))
    assert (len(names), len(book)) == (44, 44200)
    assert abs(base_summary["known_net"] + 4955.7) < .06
    (directory / "comparison.json").write_text(json.dumps(results, indent=2))
    print(summary.to_string(), results)


if __name__ == "__main__":
    main()
