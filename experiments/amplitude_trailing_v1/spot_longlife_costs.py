"""Find the round-trip cost that exhausts the observed gross move at a matured fixed range."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256, write_json


def run(source, out):
    events = pd.read_parquet(source / "episodes.parquet")
    original = pd.read_csv(source / "economics.csv")
    rows = []
    for turn in (1, 2):
        for year in [0, *sorted(events.year.unique())]:
            sample = events if year == 0 else events[events.year.eq(year)]
            known = sample[sample[f"status_{turn}"].eq(1)].copy()
            known["gross"] = known[f"net_{turn}"] + .50
            expected = original[original.after_trip.eq(turn) & original.year.eq(year)].iloc[0]
            if len(known) != expected.closed or not np.isclose(known.gross.sum(), expected.gross):
                raise ValueError("Gross outcome does not agree with the recorded fills")
            weeks = known.groupby("week").gross.agg(["sum", "count"]).reindex(sample.week.unique(), fill_value=0)
            rng = np.random.default_rng(481 + turn)
            draws = rng.integers(len(weeks), size=(8000, len(weeks)))
            n = weeks["count"].to_numpy()[draws].sum(axis=1)
            cash = weeks["sum"].to_numpy()[draws].sum(axis=1)
            ratios = np.divide(cash, n, out=np.full(len(n), np.nan), where=n > 0)
            low, high = np.nanquantile(ratios, [.025, .975])
            for charge in (0., .05, .10, .20, .50, .80):
                rows.append(dict(after_turn=turn, year=year, round_trip_cost=charge, scheduled=len(sample),
                                 filled_complete=len(known), unknown_order=int(sample[f"status_{turn}"].eq(2).sum()),
                                 known_gross=float(known.gross.sum()), known_net=float(known.gross.sum()-charge*len(known)),
                                 break_even_cost_per_fill=known.gross.mean(), break_even_low=low, break_even_high=high,
                                 net_per_fill=known.gross.mean()-charge, net_per_fill_low=low-charge,
                                 net_per_fill_high=high-charge, resampled_weeks=len(weeks)))
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "cost_per_completed_trade.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    write_json(out / "receipt.json", dict(source=sha256(Path(__file__)), episodes=sha256(source / "episodes.parquet"),
               original=sha256(source / "economics.csv"), table=sha256(dest),
               scope="The mechanical orders and close-trigger barriers are independent of fee; change only the accounting "
                     "cost, leave signal, clock, price and missing labels untouched. Computed over observed completed fills. "
                     "Weekly ratio bootstrap, USD per troy ounce. The fee scenarios represent assumed total round-trip costs."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.source, a.out)
