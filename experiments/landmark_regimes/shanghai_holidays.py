"""Natural-calendar comparison of the 09:00 Shanghai opening at the same wall clock."""
import numpy as np
import pandas as pd

from .native import OUT, load_grid


# Day-session closures from the SGE annual notices linked in REPORT_RU.md.
HOLIDAYS = {
    2023: ("01-02", "01-21/01-27", "04-05", "04-29/05-03", "06-22/06-24", "09-29/10-06"),
    2024: ("01-01", "02-10/02-17", "04-04/04-06", "05-01/05-05", "06-08/06-10",
           "09-15/09-17", "10-01/10-07"),
    2025: ("01-01", "01-28/02-04", "04-04/04-06", "05-01/05-05", "05-31/06-02",
           "10-01/10-08"),
    2026: ("01-01/01-03", "02-15/02-23", "04-04/04-06", "05-01/05-05", "06-19/06-21",
           "09-25/09-27", "10-01/10-07"),
}


def holiday_blocks():
    blocks = {}
    for year, intervals in HOLIDAYS.items():
        for interval in intervals:
            bounds = interval.split("/")
            start = f"{year}-{bounds[0]}"
            end = f"{year}-{bounds[-1]}"
            for day in pd.date_range(start, end, freq="B"):
                blocks[day] = start
    return blocks


def differences(wide):
    values = wide[[-30, 0, 30]].dropna().copy()
    values.index = pd.to_datetime(values.index)
    values = values.loc[values.index.dayofweek < 5].sort_index()
    flank = (values[-30] + values[30]) / 2
    return pd.DataFrame({"anchor": values[0], "flank": flank, "extra": values[0] - flank})


def matched_days(frame, blocks):
    nearby = pd.Timedelta(days=42)
    open_days = frame.loc[~frame.index.isin(blocks)]
    records = []
    for day, row in frame.loc[frame.index.isin(blocks)].iterrows():
        candidates = open_days.loc[open_days.index.dayofweek == day.dayofweek]
        before = candidates.loc[day-nearby:day].tail(1)
        after = candidates.loc[day:day+nearby].head(1)
        if before.empty or after.empty:
            continue
        matched = (before.iloc[0] + after.iloc[0]) / 2
        records.append({
            "day": day, "holiday": blocks[day], "before": before.index[0], "after": after.index[0],
            **{f"closed_{name}": row[name] for name in frame.columns},
            **{f"open_{name}": matched[name] for name in frame.columns},
            "open_minus_closed_extra": matched.extra - row.extra,
        })
    return pd.DataFrame(records)


def summarize(pairs):
    blocks = pairs.groupby("holiday").open_minus_closed_extra.agg(["sum", "count"]).to_numpy()
    low = high = np.nan
    if len(blocks) >= 5:
        rng = np.random.default_rng(21018)
        sampled = blocks[rng.integers(0, len(blocks), size=(6000, len(blocks)))].sum(axis=1)
        low, high = np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975])
    return dict(n=len(pairs), holiday_blocks=len(blocks), open_controls=pd.concat(
        [pairs.before, pairs.after]).nunique(), **pairs.select_dtypes("number").mean().to_dict(),
        cluster_lo=low, cluster_hi=high)


def main():
    root = OUT.parent / "amplitude_trailing_v1" / "spot_clock_2023_25_v1"
    spot = pd.read_parquet(root / "clock_observations.parquet", filters=[("clock", "==", "shanghai_0900")])
    spot_by_date = spot.pivot(index="date", columns="shift", values="post_range_bps")
    grid = load_grid()
    # Shanghai 09:00 is 01:00 UTC year-round.
    selected = grid[grid.h.eq(5) & grid.supported & grid.minute.isin([30, 60, 90])]
    gc_by_date = selected.pivot(index="day", columns="minute", values="range").rename(
        columns={30: -30, 60: 0, 90: 30})
    blocks = holiday_blocks()
    all_pairs = []
    summaries = []
    for label, wide in (("XAUUSD_M1_bps", spot_by_date), ("GC_BBO_USD_oz", gc_by_date)):
        pairs = matched_days(differences(wide), blocks)
        all_pairs.append(pairs.assign(source=label))
        summaries.append(dict(source=label, **summarize(pairs)))
    pd.concat(all_pairs, ignore_index=True).to_csv(OUT / "shanghai_holiday_pairs.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "shanghai_holidays.csv", index=False)


if __name__ == "__main__":
    main()
