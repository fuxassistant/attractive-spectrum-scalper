"""Run one decision and at most one position per scheduled episode, preserving idle and unresolved slots."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256, write_json


MANAGED = {"player", "active_player", "positive_value", "mechanical_managed"}
ENTRY_RULE = {
    "player": "primary", "same_entry_hard": "primary",
    "active_player": "active", "active_same_entry_hard": "active",
    "positive_value": "positive", "positive_same_entry_hard": "positive",
    "mechanical_hard": "mechanical", "mechanical_managed": "mechanical", "wait": "wait",
}


def choose_entries(episodes, predictions):
    """A sort within a single decision clock breaks simultaneous ties. A later candidate can never displace an earlier order."""
    schedule = episodes[["episode_id"]].sort_values("episode_id").reset_index(drop=True)
    if schedule.episode_id.duplicated().any() or predictions.event_id.duplicated().any():
        raise ValueError("Duplicate episode or action key")
    x = predictions.copy()
    if not x.episode_id.isin(schedule.episode_id).all():
        raise ValueError("An opportunity is missing its capital slot")
    if len(x) and ((x.decision_minute < x.episode_id) | (x.decision_minute + 9 > x.episode_id + 120)).any():
        raise ValueError("Decision or maximum exit escapes its capital slot")
    value = "v_managed_cash"
    if not np.isfinite(x[value]).all():
        raise ValueError("Non-finite entry forecasts")
    past = x.sort_values(["decision_minute", value, "event_id"], ascending=[True, False, True])
    mechanical = x.sort_values(["decision_minute", "event_id"])
    first = {"primary": past[past.enter_primary], "active": past[past.enter_active],
             "positive": past[past[value].round(8).gt(0)], "mechanical": mechanical}
    plans = schedule.copy()
    for tag, part in first.items():
        by_time = part.drop_duplicates("episode_id").set_index("episode_id").event_id
        plans[tag] = plans.episode_id.map(by_time).fillna(-1).astype("int64")
    plans["wait"] = -1
    return plans


def choose_exits(plans, entry_x, stop_choices):
    rows = []
    metadata = entry_x[["event_id", "decision_minute", "side"]]
    if stop_choices.event_id.duplicated().any() or metadata.event_id.duplicated().any():
        raise ValueError("Non-unique decision record")
    for role, col in ENTRY_RULE.items():
        frame = plans[["episode_id", col]].rename(columns={col: "event_id"}).copy()
        frame = frame.merge(metadata, on="event_id", how="left", validate="many_to_one")
        frame = frame.merge(stop_choices[["event_id", "gate_status", "gate_minute", "stop_action"]],
                            on="event_id", how="left", validate="many_to_one")
        submitted = frame.event_id.ne(-1)
        if frame.loc[submitted, ["side", "gate_status", "stop_action"]].isna().any().any():
            raise ValueError("Missing decision record for a selected entry")
        frame["arm"] = frame.stop_action.fillna(0).astype(int) if role in MANAGED else 0
        if not frame.arm.isin([0, 1, 2]).all() or (frame.arm.ne(0) & ~frame.gate_status.eq(1)).any():
            raise ValueError("Post-fill protection requested before its gate")
        frame["role"] = role
        rows.append(frame.drop(columns="stop_action"))
    return pd.concat(rows, ignore_index=True)


def score_book(sealed, outcomes):
    keys = ["event_id", "arm"]
    cols = ["filled", "status", "net", "gross", "mae", "giveback", "hold_min",
            "fill_minute", "exit_minute", "amendments", "strict", "favorable"]
    if outcomes.duplicated(keys).any():
        raise ValueError("Non-unique cash outcome")
    result = sealed.merge(outcomes[keys + cols], on=keys, how="left", validate="many_to_one")
    result["sent"] = result.event_id.ne(-1)
    cash = ~result.sent
    if not result.loc[~cash, "status"].isin([1, 2]).all():
        raise ValueError("Some live orders lost their execution records")
    result.loc[cash, ["net", "gross", "mae", "giveback", "hold_min", "amendments", "status"]] = 0
    for flag in ["filled", "strict", "favorable"]:
        result[flag] = result[flag].eq(True)
    result["unknown"] = result.status.eq(2)
    result["closed"] = result.status.eq(1)
    if not np.array_equal(result.unknown, result.net.isna()):
        raise ValueError("An unresolved slot has been assigned cash")
    if not result.loc[result.closed, "hold_min"].between(0, 9).all():
        raise ValueError("Nine-minute cap exceeded")
    for _, role in result[result.filled].sort_values("episode_id").groupby("role"):
        actual = role[role.closed]
        if len(actual) > 1 and (actual.fill_minute.to_numpy()[1:] < actual.exit_minute.to_numpy()[:-1]).any():
            raise ValueError("Overlapping positions in a single account")
    result["date"] = pd.to_datetime(result.episode_id, unit="m", utc=True).dt.strftime("%Y-%m-%d")
    return result


def cohort_dates():
    cfg = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
    def dates(ranges):
        return {d.strftime("%Y-%m-%d") for lo, hi in ranges for d in pd.bdate_range(lo, hi)}
    primary = dates(cfg["primary_test"]["inclusive_ranges"])
    ext = cfg["extended_test"]
    extended = dates(ext["inclusive_ranges"]) - dates(ext["exclude_ranges"])
    assert len(primary) == cfg["primary_test"]["dates"] and primary <= extended
    return {"primary": primary, "extended": extended, "extension_only": extended - primary}


def risk_path(frame):
    closed = frame[frame.closed | frame.unknown].sort_values("episode_id")
    equity = np.r_[0., closed.net.fillna(0).cumsum()]
    loss = closed.net.to_numpy() < 0
    breaks = np.r_[-1, np.flatnonzero(~loss), len(loss)]
    return float((np.maximum.accumulate(equity)-equity).max()), int(np.diff(breaks).max()-1)


def date_interval(daily):
    week = pd.to_datetime(daily.index).to_period("W-SUN")
    values = daily.groupby(week).sum().to_numpy()
    if len(values) < 5:
        return np.array([np.nan, np.nan])
    draws = np.random.default_rng(1281).integers(len(values), size=(10000, len(values)))
    return np.quantile(values[draws].sum(axis=1), [.025, .975])


def analyze(book, cohorts, out):
    totals, pairs, daily_rows, costs = [], [], [], []
    for name, dates in cohorts.items():
        part = book[book.date.isin(dates)]
        if len(part) == 0:
            continue
        roles = {r: rows.sort_values("episode_id").reset_index(drop=True) for r, rows in part.groupby("role")}
        for r, d in roles.items():
            dd, run = risk_path(d)
            completed = d[d.closed]
            totals.append(dict(cohort=name, role=r, dates=d.date.nunique(), slots=len(d), sent=int(d.sent.sum()),
                filled=int(d.filled.sum()), closed=len(completed), long=int((d.sent & d.side.eq(1)).sum()),
                short=int((d.sent & d.side.eq(-1)).sum()), unknown=int(d.unknown.sum()),
                unknown_after_fill=int((d.unknown & d.filled).sum()), observed_net=d.net.sum(), gross=d.gross.sum(),
                gate=int((d.sent & d.gate_status.eq(1)).sum()), trail_chosen=int(d.arm.gt(0).sum()),
                amended=int((d.sent & d.amendments.gt(0)).sum()), strict=int(completed.strict.sum()),
                favorable=int(completed.favorable.sum()), max_known_drawdown=dd, proven_loss_streak=run,
                median_hold_min=completed.hold_min.median(), mean_mae=completed.mae.mean(), mean_giveback=completed.giveback.mean()))
            for cost in (.20, .50, .80):
                costs.append(dict(cohort=name, role=r, flat_roundtrip=cost, closed=len(completed),
                                  known_net=completed.gross.sum()-cost*len(completed), unknown=int(d.unknown.sum())))
            for ref in ["wait", "mechanical_hard", "same_entry_hard", "active_same_entry_hard", "positive_same_entry_hard"]:
                other = roles[ref]
                if not np.array_equal(d.episode_id, other.episode_id):
                    raise ValueError("Reference schedules differ")
                same = d.event_id.eq(other.event_id) & d.arm.eq(other.arm)
                # A missing future gate can conceal a later divergent stop. Such a pair is unresolved across
                # managed vs hard roles even if both are nominally HOLD at the last observed timestamp.
                uncertain_gate = (d.unknown & d.gate_status.eq(2) &
                                  ((r in MANAGED) != (ref in MANAGED)))
                identified = same & ~uncertain_gate
                delta = (d.net - other.net).mask(identified, 0.)
                day = delta.groupby(d.date).sum()
                lo, hi = date_interval(day)
                pairs.append(dict(cohort=name, role=r, reference=ref, common_known=int((d.net.notna()&other.net.notna()).sum()),
                                  identical_unknown=int(((d.unknown | other.unknown)&identified).sum()),
                                  unresolved=int(delta.isna().sum()), paired_delta=delta.sum(), week_low=lo, week_high=hi,
                                  changed_cash=int(delta.abs().gt(1e-8).sum()), positive_dates=int(day.gt(1e-8).sum()),
                                  negative_dates=int(day.lt(-1e-8).sum()), delta_without_best_two=day.sort_values().iloc[:-2].sum()))
                daily_rows.extend(dict(cohort=name, role=r, reference=ref, date=k, delta=v) for k,v in day.items())
    outputs = {"accounts.csv":totals, "paired.csv":pairs, "by_date.csv":daily_rows, "fixed_clock_costs.csv":costs}
    out.mkdir(parents=True, exist_ok=False)
    book.to_parquet(out/"ledger.parquet", index=False)
    for file, rows in outputs.items():
        pd.DataFrame(rows).to_csv(out/file, index=False)
    write_json(out/"receipt.json", dict(source=sha256(Path(__file__)),
               files={f:sha256(out/f) for f in [*outputs,"ledger.parquet"]},
               uncertainty="Percentiles for paired net sums under calendar-week resampling when there are at least five weeks; unknown cash excluded. "
                           "Known equity draws hold unknown marks at zero and unknown orders break proven losing streaks. "
                           "Cost sensitivities retain original entry and exit prices, gate clocks and choices."))
