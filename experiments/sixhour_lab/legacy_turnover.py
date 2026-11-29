"""Walk-forward price of switching action on the original three-way value head."""
import argparse
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
from numba import njit

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream


@njit
def replay(e, close, fill, nxt, contiguous, eligible, phase, w1, b1, w2, b2,
           equity, position, initial, cost, floor, leverage, reward_scale, margin, free_exit, can_switch=None,
           flat_first=False, decision_anchor=0.):
    pnl = np.empty(len(e))
    entries = np.zeros(len(e), np.int64)
    actions = np.empty(len(e), np.int8)
    turnover = np.zeros(len(e), np.int64)
    for i in range(len(e)):
        x = np.zeros(68)
        x[:64] = e[i]
        x[65 + position] = 1
        reference = decision_anchor if decision_anchor > 0. else equity
        x[67] = np.log(max(.01, min(100., reference / initial)))
        value = w2 @ np.maximum(w1 @ x + b1, 0.) + b2
        chosen = position
        legal_position = phase[i] > 0 and equity > floor and close[i] <= leverage * equity
        if not legal_position:
            chosen = 0
        elif can_switch is None or can_switch[i]:
            score = value[position + 1]
            for action in range(-1, 2):
                allowed = (action == 0 or action == position or eligible[i])
                if not allowed:
                    continue
                penalty = 0. if free_exit and action == 0 else (
                    margin * abs(action - position) * cost * reward_scale / reference)
                candidate = value[action + 1] - penalty
                if candidate > score + 1e-8:
                    score = candidate
                    chosen = action
        if flat_first and abs(chosen-position)==2:
            chosen=0
        if chosen and chosen != position and not contiguous[i]:
            chosen = position
        change = abs(chosen - position)
        pnl[i] = position * (fill[i] - close[i]) + chosen * (nxt[i] - fill[i]) - cost * change
        equity += pnl[i]
        entries[i] = int(chosen != 0 and chosen != position)
        turnover[i] = change
        position = chosen
        actions[i] = chosen
    return equity, position, pnl, entries, turnover, actions


GRID = {"parent": (0., False), **{
    f"{scope}_{k:g}": (k, scope == "enter") for scope in ("all", "enter") for k in (.5, 1., 2., 4.)}}
ADAPT = ("daily_20", "weekly_20", "weekly_60")


def pick(history, n):
    if len(history) < n:
        return "parent"
    windows = np.array([[record[arm] for arm in GRID] for record in history[-n:]])
    median = np.median(windows.reshape(n // 5, 5, len(GRID)).sum(axis=1), axis=0)
    highest = np.max(median)
    return "WAIT" if highest <= 0 else list(GRID)[np.argmax(median)]


def run(seed, training_cost, fees, until,source_key=None):
    import torch
    key = source_key or f"seed{seed}_oneway{training_cost:g}"
    save = RESULT / key
    if (save / "turnover_scores.csv").exists():
        return
    while not (save / "metrics.csv").exists():
        if datetime.now(timezone.utc) >= until:
            return
        time.sleep(25)
    data = upstream(key)
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue, embeddings, head_arrays

    src = SCRATCH / key
    config = Config(**json.loads((src / "run_contract.json").read_text())["config"])
    norm = json.loads((src / "normalizer.json").read_text())
    names = data.manifest["feature_names"]
    model = ActionValue(names, range(len(names)), data.manifest["ordered_visit_features"],
                        np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = model.to(device).eval()
    states = {(c, arm): (config.initial_equity, 0) for c in fees for arm in [*GRID, *ADAPT, "WAIT"]}
    history = {c: [] for c in fees}
    chosen = {}
    ledger = []
    for folder in sorted((src / "weeks").iterdir()):
        if not folder.is_dir():
            continue
        ref = pd.read_parquet(folder / "enriched_adaptive_decisions.parquet",
                              columns=["available_ms", "equity_after", "position", "mark_ms"])
        ids = data.time.searchsorted(ref.available_ms.to_numpy())
        assert np.array_equal(ref.available_ms.to_numpy(), data.time[ids])
        day = ref.available_ms.to_numpy() // 86400000
        groups = np.split(np.arange(len(day)), np.flatnonzero(np.diff(day) != 0) + 1)
        model.load_state_dict(torch.load(folder / "adaptive.pt", weights_only=True, map_location=device))
        e = embeddings(model, data, ids)
        head = head_arrays(model)
        for order, sel in enumerate(groups):
            date = pd.Timestamp(int(day[sel[0]]), unit="D").strftime("%Y-%m-%d")
            stamp = int(ref.available_ms.iloc[sel[0]])
            source = ids[sel]
            raw = tuple(np.asarray(arr[source]) for arr in (
                data.close, data.fill, data.next_close, data.fill_contiguous, data.eligible, data.phase))
            for fee in fees:
                past = [r for r in history[fee] if r["mature"] < stamp]
                out = {}
                for arm in [*GRID, *ADAPT, "WAIT"]:
                    if arm in ADAPT:
                        if arm.startswith("daily") or order == 0:
                            chosen[fee, arm] = pick(past, int(arm.split("_")[1]))
                        variant = chosen[fee, arm]
                    else:
                        variant = arm
                    if variant == "WAIT":
                        # A previous day's open trade is closed at this day's
                        # first executable mark rather than silently discarded.
                        uses = (*raw[:-1], np.zeros_like(raw[-1]))
                        m, exempt = 0., False
                    else:
                        uses = raw
                        m, exempt = GRID[variant]
                    eq0, pos0 = states[fee, arm]
                    eq, pos, cash, opens, qty, acts = replay(
                        e[sel], *uses, *head, eq0, pos0, config.initial_equity, fee,
                        config.minimum_equity, config.max_leverage, config.reward_scale, m, exempt)
                    states[fee, arm] = (eq, pos)
                    if arm == "parent" and training_cost == fee:
                        assert np.array_equal(acts, ref.position.to_numpy()[sel])
                        assert abs(eq - ref.equity_after.iloc[sel[-1]]) < 1e-5
                    out[arm] = eq - eq0
                    ledger.append(dict(day=date, week=folder.name, fee=fee, arm=arm, choice=variant,
                                       pnl=eq-eq0, entries=opens.sum(), fills=qty.sum(), end_position=pos,
                                       latest_known=max((r["mature"] for r in past), default=-1),
                                       start=stamp))
                out["mature"] = int(ref.mark_ms.iloc[sel].max())
                history[fee].append(out)
    d = pd.DataFrame(ledger)
    assert (d.latest_known < d.start).all()
    d.to_parquet(save / "turnover_days.parquet", index=False)
    orig = pd.read_csv(save / "weekly_results.csv")
    full = set(orig.query("policy=='enriched_adaptive' and full_calendar_week").week)
    stats = []
    for (fee, arm), frame in d.groupby(["fee", "arm"]):
        for split, left, right in (("all", "2025-01-01", "2026-09-10"), ("2025", "2025-01-01", "2025-12-31"),
                                   ("2026", "2026-01-01", "2026-09-10")):
            sub = frame[frame.day.between(left, right)]
            week_group = sub[sub.week.isin(full)].groupby("week").pnl
            w = week_group.sum()
            w = w[week_group.size().eq(frame.groupby("week").size().reindex(w.index))]
            stats.append(dict(split=split, fee=fee, arm=arm, full_weeks=len(w), full_week_median=w.median(),
                              green_weeks=(w > 0).sum(), flat_weeks=(w == 0).sum(), worst_week=w.min(),
                              days=len(sub), total=sub.pnl.sum(), entries=sub.entries.sum(), fills=sub.fills.sum(),
                              at_least_two=(sub.entries >= 2).sum(), wait_dates=sub.choice.eq("WAIT").sum(),
                              worst_day=sub.pnl.min(), without_best3=sub.pnl.sum()-sub.pnl.nlargest(3).sum()))
    pd.DataFrame(stats).to_csv(save / "turnover_scores.csv", index=False)
    print(key, "turnover panel finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", required=True)
    args = parser.parse_args()
    for cost in (.1, .225):
        run(31, cost, sorted({cost, .2, .225, .25}), datetime.fromisoformat(args.until))
