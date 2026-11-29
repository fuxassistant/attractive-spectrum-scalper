"""Rebuild weekly qualification and capital allocation using each scenario's own prior payouts.

Input is the physical repricing receipt for the 2,500 initial race recommendations.
All previous offers with resolved executable outcomes are observable shadow examples,
including those the portfolio declined or could not take because it was occupied.
The six-class race forecast and initial confidence gate stay fixed in this audit.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
NS = 1_000_000_000


def read_inputs():
    cols = ["origin_id", "variant", "p_follow", "p_reach", "fold_id"]
    preds = pd.read_parquet(RUN / "race/predictions.parquet", columns=cols)
    preds = preds[preds.variant.eq("race_tree")].set_index("origin_id", verify_integrity=True)
    cond = pd.read_parquet(RUN / "race/conditional.parquet").set_index("origin_id", verify_integrity=True)
    cond = cond.loc[preds.index]
    weights = cond[[f"p_tree_{k}" for k in range(6)]].to_numpy()
    reach = cond[[f"reach_{k}" for k in range(6)]].to_numpy()
    side = cond[[f"follow_if_reached_{k}" for k in range(6)]].to_numpy()
    mixture = (weights * reach).sum(axis=1)
    np.testing.assert_array_equal(mixture, preds.p_reach)
    np.testing.assert_array_equal((weights * reach * side).sum(axis=1) / mixture, preds.p_follow)
    d = pd.read_parquet(RUN / "evaluation/release_latency_offers.parquet")
    d = d.sort_values(["signal_ns", "priority", "origin_id"]).reset_index(drop=True)
    wanted = preds.index[(preds.p_follow >= .55) | (preds.p_follow <= .45)]
    assert len(preds) == 44_200 and len(d) == 2_500 and d.origin_id.is_unique
    assert set(wanted) == set(d.origin_id)
    np.testing.assert_array_equal(d.p_follow, preds.loc[d.origin_id, "p_follow"])
    np.testing.assert_array_equal(d.action, np.where(d.p_follow >= .55, 1, -1))
    d["fold_id"] = preds.loc[d.origin_id, "fold_id"].to_numpy()
    times = pd.to_datetime(d.signal_ns, unit="ns", utc=True)
    ny = times.dt.tz_convert("America/New_York").dt.hour.to_numpy()
    london = times.dt.tz_convert("Europe/London").dt.hour.to_numpy()
    phase = np.select([ny == 8, ny == 16, london == 8],
                      ["NY open", "NY close", "London open"], d.session_bucket)
    vwap_sign = np.where(d.o_day_vwap_dist.isna(), -1, (d.o_day_vwap_dist >= 0).astype(int))
    keys = list(zip(phase, d.base, d.action, vwap_sign))
    return d, keys


def context_and_global(d, keys, ms, surcharge):
    cash = d[f"cash_{ms}"].to_numpy() - surcharge
    close = d[f"close_{ms}"].to_numpy()
    fold = d.fold_id.to_numpy()
    clock = d.signal_ns.to_numpy()
    confidence = np.abs(d.p_follow.to_numpy() - .5)
    context = np.ones(len(d), dtype=bool)
    global_gate = context.copy()
    for week in range(4, 44):
        current = np.flatnonzero(fold == week)
        if not len(current):
            continue
        past = (fold >= max(0, week - 8)) & (fold < week)
        mature = past & (close >= 0) & (close < clock[current].min()) & np.isfinite(cash)
        if not mature.any():
            continue
        stats = defaultdict(lambda: [0, 0.])
        for i in np.flatnonzero(mature):
            for depth in range(1, 5):
                key = keys[i][:depth]
                stats[key][0] += 1
                stats[key][1] += cash[i]
        for i in current:
            score = 0.
            for depth in range(1, 5):
                count, total = stats[keys[i][:depth]]
                score = (total + 40 * score) / (40 + count)
            if count >= 12 and score < 0 and confidence[i] < .075:
                context[i] = False
        bound = np.quantile(confidence[past], 1 - context[past].mean())
        global_gate[current] = confidence[current] >= bound
    return context, global_gate


def replay(d, asks, ms, surcharge):
    cash = d[f"cash_{ms}"].to_numpy() - surcharge
    close = d[f"close_{ms}"].to_numpy()
    accepted = []
    free = -1
    for i, signal in enumerate(d.signal_ns.to_numpy()):
        if asks[i] and signal >= free:
            accepted.append(i)
            free = close[i] if close[i] >= 0 else signal + 901 * NS
    realized = cash[accepted]
    finite = np.isfinite(realized)
    return dict(asked=int(asks.sum()), accepted=len(accepted), known=int(finite.sum()),
                unknown=int((~finite).sum()), net_usd_per_oz=round(realized[finite].sum(), 6))


def main():
    d, keys = read_inputs()
    frozen, global_frozen = context_and_global(d, keys, 100, 0.)
    primary = replay(d, frozen, 100, 0.)
    assert primary == dict(asked=2168, accepted=1752, known=1705, unknown=47, net_usd_per_oz=293.3)
    ref = replay(d, global_frozen, 100, 0.)
    assert ref == dict(asked=2227, accepted=1771, known=1725, unknown=46, net_usd_per_oz=269.6)
    baseline = replay(d, np.ones(len(d), dtype=bool), 100, 0.)
    assert baseline == dict(asked=2500, accepted=1979, known=1924, unknown=55, net_usd_per_oz=82.5)
    rows = []
    for ms in [50, 100, 200, 500]:
        for surcharge in [0., .10, .20]:
            context, global_gate = context_and_global(d, keys, ms, surcharge)
            for name, asks in [("frozen_100ms_context", frozen), ("own_history_context", context),
                               ("own_history_global", global_gate)]:
                rows.append(dict(latency_ms=ms, adverse_usd_per_oz_round_trip=surcharge, policy=name,
                                 changed_vs_frozen_context=int(np.count_nonzero(asks != frozen)),
                                 **replay(d, asks, ms, surcharge)))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "independent_feedback.csv", index=False)
    print(out[out.policy.eq("own_history_context")].to_string(index=False))


if __name__ == "__main__":
    main()
