"""Reproduce the timing checks in the 2026-11-25 research inventory."""

import argparse
import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / ".worktrees" / "arena-v1"
LEDGER = ROOT / "data" / "research" / "arena_v1" / "mech" / "ledger_v4"


def compare_signal_spreads(offers, captures):
    """Use the last publication at the signal, retaining invalid publications."""
    comparable = different = crossed = 0
    utc_dates = pd.to_datetime(offers.sig_ns, utc=True).dt.strftime("%Y-%m-%d")
    for day, group in offers.groupby(utc_dates):
        capture = captures.get(day)
        if capture is None:
            continue
        quotes = pd.read_parquet(
            Path(capture["market"]) / "quotes.parquet",
            columns=["available_ns", "bid_nano", "ask_nano", "valid", "epoch"],
        )
        clock = quotes.available_ns.to_numpy()
        if not len(clock):
            continue
        if not quotes.available_ns.is_monotonic_increasing:
            raise ValueError(f"Unordered quote publications on {day}")
        signal = group.sig_ns.to_numpy()
        previous = np.searchsorted(clock, signal, side="right") - 1
        index = np.maximum(previous, 0)
        bid = quotes.bid_nano.to_numpy()[index]
        ask = quotes.ask_nano.to_numpy()[index]
        ok = (
            (previous >= 0)
            & (group.symbol.to_numpy() == capture["entry"]["selection"]["symbol"])
            & quotes.valid.to_numpy()[index]
            & (quotes.epoch.to_numpy()[index] >= 0)
            & (bid > 0)
            & (ask > bid)
            & (signal - clock[index] <= 30_000_000_000)
        )
        at_signal = ask - bid
        at_fill = np.rint(group.p_spread_e.to_numpy() * 1e9).astype(np.int64)
        comparable += int(ok.sum())
        different += int((ok & (at_signal != at_fill)).sum())
        crossed += int((ok & ((at_signal <= 500_000_000) != (at_fill <= 500_000_000))).sum())
    return dict(comparable=comparable, unavailable=len(offers) - comparable,
                changed_value=different, changed_side_of_050=crossed)


def patient_example(mechanics):
    # Both tapes contain only wide spreads at seconds 0 and 4. The later tape
    # either stays silent until 11 or publishes a narrow spread at second 8.
    seconds = {}
    for name, times, spreads in [
        ("silent_until_11", [0, 4, 11], [8, 8, 8]),
        ("narrow_at_8", [0, 4, 8, 11], [8, 8, 4, 8]),
    ]:
        clock = np.array(times, dtype=np.int64) * mechanics.NS
        bid = np.full_like(clock, 100_000_000_000)
        ask = bid + np.array(spreads, dtype=np.int64) * 100_000_000
        row = mechanics._patient.py_func(clock, bid, ask, 0, mechanics.PATIENT_WAIT_NS,
                                         mechanics.PATIENT_SPREAD_NANO)
        seconds[name] = int(clock[row] // mechanics.NS)
    return seconds


def ledger_audit():
    from arena import mechanics
    from arena.sources import FullMbo
    from spectrum.representation.session import session_bounds

    columns = ["session", "symbol", "gen", "side", "sig_ns", "entry_ns", "p_entry_ns",
               "p_spread_e", "xsp_p_h60", "why_p_h60"]
    ledger = pd.read_parquet(LEDGER / "ledger.parquet", columns=columns)
    eligible = ledger[~ledger.gen.str.startswith("random") & ledger.p_entry_ns.notna()]
    fill_time = eligible.p_entry_ns.astype("int64")
    lag_ms = (fill_time - eligible.sig_ns) / 1e6
    wide = eligible.p_spread_e > 0.50
    # Nullable timestamps in this particular ledger are doubles. At this epoch
    # their rounding is below one microsecond, so use a 1-us exclusion margin.
    before_deadline = (eligible.entry_ns + mechanics.PATIENT_WAIT_NS - fill_time) > 1_000

    cell = "clk_nyo_fade|p_h60"
    account = pd.read_parquet(LEDGER / "accounts_tagged.parquet",
                              filters=[("cell", "==", cell), ("scored", "==", True)],
                              columns=["session", "gen", "side", "entry_t", "net"])
    ny_offers = eligible.loc[eligible.gen.eq("clk_nyo_fade")]
    trades = account.merge(ny_offers, left_on=["session", "gen", "side", "entry_t"],
                           right_on=["session", "gen", "side", "p_entry_ns"], validate="one_to_one")
    if len(trades) != len(account):
        raise ValueError("Some New York account trades have no matching offer")
    sessions = pd.read_parquet(LEDGER / "summaries.parquet", columns=["session", "end_ns"])
    nominal_close = sessions.session.map(lambda day: session_bounds(day)[1])
    early = sessions[nominal_close - sessions.end_ns > 3600 * mechanics.NS]
    return dict(
        all_offers=len(ledger), nonrandom_patient_fills=len(eligible),
        later_than_signal=int((lag_ms > 0).sum()),
        signal_to_fill_ms_median=round(float(lag_ms.median()), 3),
        signal_to_fill_ms_p95=round(float(lag_ms.quantile(0.95)), 3),
        spread=compare_signal_spreads(eligible, FullMbo()._captures()),
        wide_fallback_entries=int(wide.sum()),
        wide_entries_over_1us_before_wait_expires=int((wide & before_deadline).sum()),
        patient_example_fill_second=patient_example(mechanics),
        sessions_last_quote_over_one_hour_before_nominal_close=early.session.to_list(),
        ny_fade=dict(cell=cell, accepted=len(trades), net_usd_per_oz=round(float(trades.net.sum()), 2),
                     timer_exits=int(trades.why_p_h60.eq(1).sum()),
                     wide_entries=int(trades.p_spread_e.gt(0.5).sum()),
                     wide_exits=int(trades.xsp_p_h60.gt(0.5).sum())),
    )


def synthetic_control():
    from arena.lab import run

    recipe = runpy.run_path(str(ARENA / "tests" / "test_arena.py"))["synthetic_cfg"]
    results = []
    # Reuse the exact project fixture and its train/calibration/test split.
    # Each pair sees the same tape and differs only in one visible column.
    with TemporaryDirectory(prefix="gc-inventory-synthetic-") as scratch:
        scratch = Path(scratch)
        for seed in (5, 6, 7):
            for edge in (0.03, 0.0):
                visible = None
                for show_flow in (True, False):
                    cfg = recipe(data={"seed": seed, "edge": edge},
                                 features={"drop": [] if show_flow else [r"^store\.syn_flow$"]})
                    result = run(cfg, cache_root=scratch / "cache", trials_path=scratch / "trials.jsonl",
                                 log=lambda *_: None)
                    metrics = result["summary"]
                    current = set(result["manifest"]["features"]["visible"])
                    if show_flow:
                        visible = current
                    elif visible - current != {"store.syn_flow"} or current - visible:
                        raise ValueError("Expected only store.syn_flow to change visibility")
                    results.append(dict(seed=seed, edge=edge, show_flow=show_flow,
                                        test_days=metrics["days"], trades=metrics["trades"],
                                        net_usd_per_oz=round(metrics["total_usd_oz"], 2)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("ledger", "synthetic"))
    choice = parser.parse_args().check
    entry = "arena/mechanics.py" if choice == "ledger" else "tests/test_arena.py"
    if not (ARENA / entry).is_file():
        parser.error(f"This check requires {ARENA / entry}")
    sys.path.insert(0, str(ARENA))
    result = ledger_audit() if choice == "ledger" else synthetic_control()
    print(json.dumps(result, indent=2, allow_nan=False))
