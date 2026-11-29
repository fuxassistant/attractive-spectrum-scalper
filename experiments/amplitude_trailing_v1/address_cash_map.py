"""Measure the value of past protective exits at the proposed entry price on earlier GC sessions."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256, write_json


DAY = 86400 * 10 ** 9
RADII = (0, 2, 10)
OFFSETS = (0, -20, 20)
SHRINK = 6


def read_orders(study, date):
    folder = study / "days" / date
    origins = pd.read_parquet(folder / "origins.parquet", columns=[
        "origin_id", "decision_ns", "symbol", "lower", "upper", "position_frac", "spread", "width", "iterations",
    ])
    entries = pd.read_parquet(folder / "entries.parquet", filters=[("entry_mode", "=", "return")],
                              columns=["entry_id", "origin_id", "side", "entry_level", "entry_status"])
    orders = entries.merge(origins, on="origin_id", validate="many_to_one")
    orders = orders[orders.side.eq(np.where(orders.position_frac <= .5, 1, -1))].copy()
    orders["address_tick"] = np.rint(orders.entry_level * 10).astype("int64")
    if not np.allclose(orders.address_tick, orders.entry_level * 10, atol=1e-7, rtol=0):
        raise ValueError("Entry threshold is off the GC tick")
    for role, policy in (("hard", 0), ("fast", 2)):
        data = pd.read_parquet(folder / "outcomes.parquet", filters=[("policy_id", "=", policy)],
                               columns=["entry_id", "status", "net", "exit_offset_ns"])
        data = data.rename(columns={name: f"{role}_{name}" for name in data if name != "entry_id"})
        orders = orders.merge(data, on="entry_id", validate="one_to_one")
        flat = orders[f"{role}_status"].isin([0, 3])
        orders.loc[flat, f"{role}_net"] = 0.
    orders["date"] = date
    orders["pair_gain"] = orders.fast_net - orders.hard_net
    orders["mature_ns"] = orders.decision_ns + orders[["hard_exit_offset_ns", "fast_exit_offset_ns"]].max(axis=1)
    return orders


def causal_states(orders):
    histories = defaultdict(deque)
    records = []
    for row in orders.sort_values("decision_ns").itertuples(index=False):
        past = histories[(row.symbol, row.side)]
        while past and row.decision_ns - past[0][0] > 7 * DAY:
            past.popleft()
        if past and past[-1][0] >= row.decision_ns:
            raise ValueError("A donor outcome has not matured")
        ticks = np.fromiter((v[1] for v in past), dtype=np.int64)
        gains = np.fromiter((v[2] for v in past), dtype=float)
        prior = gains.mean() if len(gains) else 0.
        info = dict(entry_id=row.entry_id, prior_n=len(gains), prior_gain=prior)
        for radius in RADII:
            for offset in OFFSETS:
                use = abs(ticks - (row.address_tick + offset)) <= radius
                key = f"r{radius}_d{offset}"
                support = int(use.sum())
                info[f"{key}_n"] = support
                info[f"{key}_gain"] = (gains[use].sum() + SHRINK * prior) / (support + SHRINK)
        records.append(info)
        if row.hard_status == 1 and row.fast_status == 1:
            if not row.decision_ns <= row.mature_ns < row.decision_ns + 720 * 10 ** 9:
                raise ValueError("A completed counterfactual exceeded the next account clock")
            past.append((row.mature_ns, row.address_tick, row.pair_gain))
    return pd.DataFrame(records)


def compare(orders):
    summary = []
    common = orders.pair_gain.notna()
    for radius in RADII:
        for offset in OFFSETS:
            key = f"r{radius}_d{offset}"
            count = orders[f"{key}_n"]
            pick = orders[f"{key}_gain"] > 0
            global_pick = orders.prior_gain > 0
            # Every appointment is set before entry; both arms share the same original order.
            cash = orders.fast_net.where(pick, orders.hard_net)
            addition = (pick.astype(int) - global_pick.astype(int)) * orders.pair_gain
            daily = addition.groupby(orders.date).sum().to_numpy()
            draws = np.random.default_rng(348).integers(len(daily), size=(8000, len(daily)))
            low, high = np.quantile(daily[draws].sum(axis=1), [.025, .975])
            summary.append(dict(radius_ticks=radius, control_offset_ticks=offset, dates=orders.date.nunique(),
                                proposals=len(orders), filled=int(orders.entry_status.eq(1).sum()),
                                opportunities_with_prior=int(count.gt(0).sum()), with_three=int(count.ge(3).sum()),
                                days_with_three=orders.loc[count.ge(3), "date"].nunique(),
                                times_fast=int(pick.sum()), changed_vs_prior=int(pick.ne(global_pick).sum()),
                                common_pairs=int(common.sum()), known_net=float(cash.sum()), unknown=int(cash.isna().sum()),
                                paired_vs_hard=float((pick * orders.pair_gain).sum()),
                                paired_vs_prior=float(daily.sum()), low=float(low), high=float(high)))
    return pd.DataFrame(summary)


def run(study, out):
    dates = sorted(d for d in json.loads((study / "protocol.json").read_text())["dates"] if d < "2026-03-01")
    orders = pd.concat([read_orders(study, date) for date in dates], ignore_index=True)
    states = causal_states(orders)
    full = orders.merge(states, on="entry_id", validate="one_to_one")
    scored = full[full.date >= "2025-12-01"].copy()
    result = compare(scored)
    atlas = scored.groupby(["symbol", "side", "entry_level"], as_index=False).agg(
        first_date=("date", "min"), last_date=("date", "max"), dates=("date", "nunique"),
        proposals=("entry_id", "size"), fills=("entry_status", lambda s: s.eq(1).sum()),
        unknown_hard=("hard_net", lambda s: s.isna().sum()), common_known=("pair_gain", "count"),
        hard_net=("hard_net", "sum"), same_entry_fast_minus_hard=("pair_gain", "sum"),
        past_rotations_mean=("iterations", "mean"), quoted_spread_mean=("spread", "mean"),
    )
    out.mkdir(parents=True, exist_ok=False)
    # The before-entry table is safe to join at the current clock. Realised outcomes live separately.
    prefix = ["date", "symbol", "decision_ns", "origin_id", "entry_id", "side", "lower", "upper",
              "entry_level", "address_tick", "width", "spread", "iterations"]
    scored[prefix + [k for k in states if k != "entry_id"]].to_parquet(out / "asof_price_history.parquet", index=False)
    scored[["entry_id", "entry_status", "hard_status", "fast_status", "mature_ns", "hard_net", "fast_net",
            "pair_gain"]].to_parquet(out / "outcomes.parquet", index=False)
    atlas.to_csv(out / "absolute_prices.csv", index=False)
    result.to_csv(out / "summary.csv", index=False)
    names = ["absolute_prices.csv", "summary.csv", "asof_price_history.parquet", "outcomes.parquet"]
    write_json(out / "receipt.json", dict(source=sha256(Path(__file__)), upstream=sha256(study / "receipt.json"),
               artifacts={name: sha256(out / name) for name in names}, dates=dates, scoring_dates=sorted(scored.date.unique()),
               scope="Pre-March descriptive development. Cross-session address history uses prior seven calendar days, "
                     "same contract and side, both exits demonstrably settled. Target is paired effect of fast instead of hard. "
                     "Confirmed returns nearest the edge, nonoverlapping twelve-minute clock. All price atlas sums are "
                     "retrospective. Shifted addresses are negative controls. No order is sent.",
               scheduled=int(sum(len(pd.read_parquet(study / "days" / d / "origins.parquet", columns=["origin_id"]))
                                 for d in scored.date.unique())), price_levels=len(atlas), prior_strength=SHRINK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.study, args.out)
