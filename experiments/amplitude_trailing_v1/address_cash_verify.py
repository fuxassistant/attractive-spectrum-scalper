"""Recompute usable nearby-address outcomes with independent time filters over the published ledgers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256, write_json


def run(folder):
    x = pd.read_parquet(folder / "asof_price_history.parquet")
    y = pd.read_parquet(folder / "outcomes.parquet")
    settled = x.merge(y, on="entry_id", validate="one_to_one")
    settled = settled[settled.hard_status.eq(1) & settled.fast_status.eq(1)]
    groups = {(symbol, side): rows for (symbol, side), rows in settled.groupby(["symbol", "side"])}
    # No unpublished November history is needed once the full seven-day window falls within these tables.
    margin = 7 * 86_400 * 10 ** 9
    eligible = x[x.decision_ns.gt(x.decision_ns.min() + margin)]
    comparisons = 0
    for row in eligible.to_dict("records"):
        market = groups[(row["symbol"], row["side"])]
        t = row["decision_ns"]
        before = market[market.mature_ns.between(t - margin, t, inclusive="left")]
        if not before.decision_ns.lt(t).all() or row["prior_n"] != len(before):
            raise AssertionError("As-of count differs")
        gain = before.fast_net - before.hard_net
        prior = gain.mean() if len(before) else 0.
        if not np.isclose(prior, row["prior_gain"], atol=1e-10):
            raise AssertionError("Global side estimate differs")
        for radius in (0, 2, 10):
            for offset in (0, -20, 20):
                target = row["entry_level"] + .1 * offset
                near = (before.entry_level - target).abs() <= .1 * radius + 1e-7
                count = int(near.sum())
                expected = (gain[near].sum() + 6 * prior) / (count + 6)
                key = f"r{radius}_d{offset}"
                if count != row[f"{key}_n"] or not np.isclose(expected, row[f"{key}_gain"], atol=1e-10):
                    raise AssertionError("Nearby-address amount or support differs")
                comparisons += 1
    write_json(folder / "asof_verification.json", dict(
        code=sha256(Path(__file__)), source=sha256(folder / "receipt.json"), observations=len(eligible),
        days=int(eligible.date.nunique()), count_and_cash_checks=comparisons,
        scope="Independent time-range, contract, side and floating-price filters over all saved rows with a full seven-day history.",
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
