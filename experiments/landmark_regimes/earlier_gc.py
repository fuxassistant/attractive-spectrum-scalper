"""Disjoint historical replay of the selected clocks on native GC executable quotes."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.small_take_player.inputs import HISTORY
from .calendar import MIN
from .clock_trades import bracket, market_calls
from .events import week_interval
from .native import OUT, observe
from .shanghai_holidays import holiday_blocks


NYSE_CLOSED = {"2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16"}
SGE_CLOSED = set(holiday_blocks())
CLOCKS = (("SGE_open", "09:00", "Asia/Shanghai"), ("SGE_AM", "10:15", "Asia/Shanghai"),
          ("NYSE", "09:30", "America/New_York"))
OFFSETS = (-25, -5, 0, 5, 25)


def day_events(day):
    data = tape(day)
    windows, signals = [], []
    for name, wall, zone in CLOCKS:
        closed = day in NYSE_CLOSED if name == "NYSE" else pd.Timestamp(day) in SGE_CLOSED
        if closed:
            continue
        stamp = pd.Timestamp(f"{day} {wall}", tz=zone).value
        observed = {}
        for offset in OFFSETS:
            start = stamp + offset * MIN
            obs = observe(data, start, start + 5 * MIN)
            observed[offset] = obs
            windows.append(dict(day=day, clock=name, offset=offset, **obs))
        prefix = observed[-5]
        past = SimpleNamespace(**prefix) if prefix["supported"] else None
        calls = market_calls(data, stamp, past, midnight=False)
        for rule, (at, side, setup) in calls.items():
            trial = dict(day=day, clock=name, rule=rule, signal_ns=at, side=side, setup=setup)
            for label, direction in (("follow", side), ("mirror", -side)):
                value, _, reason = bracket(data, at, direction) if at >= 0 else (np.nan, -1, setup)
                trial[label] = value
                trial[label + "_status"] = reason
            signals.append(trial)
    return windows, signals


def summarize_windows(frame):
    rows = []
    for name, group in frame.groupby("clock"):
        counts = group.groupby("day").fill_supported.sum()
        complete = group[group.day.isin(counts.index[counts == len(OFFSETS)])]
        for metric in ("range", "big8", "flat2"):
            wide = complete.pivot(index="day", columns="offset", values=metric)
            control = (wide[-25] + wide[25]) / 2
            delta = wide[0] - control
            low, high = week_interval(delta.to_numpy(), wide.index.to_numpy())
            rows.append(dict(clock=name, metric=metric, available_days=len(counts), paired_days=len(wide),
                             pre=wide[-5].mean(), post=wide[0].mean(), next5=wide[5].mean(),
                             control=control.mean(), delta=delta.mean(), week_lo=low, week_hi=high))
    return pd.DataFrame(rows)


def main():
    dates = sorted(day for day in HISTORY if "2025-10-01" <= day < "2026-04-01")
    windows, signals = [], []
    with ProcessPoolExecutor(3) as pool:
        for samples, calls in pool.map(day_events, dates):
            windows.extend(samples)
            signals.extend(calls)
    frame = pd.DataFrame(windows)
    trades = pd.DataFrame(signals)
    frame.to_parquet(OUT / "earlier_gc_windows.parquet", index=False)
    trades.to_parquet(OUT / "earlier_gc_entries.parquet", index=False)
    summarize_windows(frame).to_csv(OUT / "earlier_gc.csv", index=False)
    active = trades.loc[trades.signal_ns >= 0]
    summary = active.groupby(["clock", "rule"]).agg(
        entries=("day", "count"), known_follow=("follow", "count"), net=("follow", "sum"),
        known_mirror=("mirror", "count"), mirror_net=("mirror", "sum"))
    summary.to_csv(OUT / "earlier_gc_trades.csv")


if __name__ == "__main__":
    main()
