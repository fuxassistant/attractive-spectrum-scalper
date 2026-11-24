"""Development addendum: repeated single-side entries on one frozen range."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import episodes, kernel
from .run import dump, sha256

NS = kernel.NS
GAME_S, LOOKBACK_S, GRID_S, COOLDOWN_S = 540, 360, 720, 1
POLICIES = ("FIRST_ONLY", "REPEAT", "STOP_AFTER_FIRST_LOSS")


def repeat_menu(plans):
    subset = plans[(plans.zone_fraction == .15) & (plans.target_fraction == .50)
                   & (plans.stop_fraction == .10) & plans.horizon_s.isin([180, 540])]
    if len(subset) != 16:
        raise ValueError("Expected the frozen 16-plan addendum menu")
    return subset


def levels(plan, lower, upper, cfg):
    side = plan.side
    edge = lower if side == 1 else upper
    width = upper - lower
    tick = cfg["tick"]
    def snap(price):
        return round(float(np.rint(price / tick)) * tick, 8)
    stop = snap(edge - side * width * plan.stop_fraction)
    stop = min(stop, snap(edge)-tick) if side == 1 else max(stop, snap(edge)+tick)
    confirm = max(tick, snap(cfg["return_fraction"]*width)) if plan.entry_mode == "return" else 0.
    return np.array([side, snap(edge+side*width*plan.zone_fraction), confirm,
                     snap(edge+side*width*plan.target_fraction), round(stop, 8),
                     plan.horizon_s, plan.grace_s, plan.extra_adverse], dtype=float)


def replay_game(t, bid, ask, origin, plan, cfg, admission):
    """Record every order attempt including unfilled and censored attempts."""
    end = origin + GAME_S * NS
    arm = origin
    gap = round(cfg["max_gap_s"] * NS)
    latency = round(cfg["latency_ms"] * 1e6)
    base_ttl = round(cfg["entry_ttl_s"] * NS)
    attempts = []
    while arm < end:
        ttl = min(base_ttl, end-arm)
        row = dict(attempt=len(attempts)+1, arm_ns=arm, expiry_ns=arm+ttl,
                   entry_ns=-1, exit_ns=-1, status="UNKNOWN", reason="UNSUPPORTED_REARM",
                   hold_s=np.nan, net=np.nan, mae=np.nan, mfe=np.nan, giveback=np.nan,
                   entry_price=np.nan, exit_price=np.nan)
        attempts.append(row)
        i = np.searchsorted(t, arm, "right")-1
        if i < 0 or arm > t[-1] or arm-t[i] > gap:
            break
        allowed = admission(arm)
        if allowed is None:
            break
        if not allowed:
            row.update(status="NO_ENTRY", reason="REARM_DISABLED")
            break
        status, reason, idx, entry = kernel._entry(t, bid, ask, i, arm, plan, ttl, latency, gap)
        if status != 1:
            row.update(status=kernel.STATUS_NAMES[status], reason=kernel.REASON_NAMES[reason])
            break
        if entry == end:
            row.update(status="MISSED", reason="NO_HOLD_TIME")
            break
        effective = plan.copy()
        effective[5] = min(plan[5], (end-entry)/NS)
        raw = np.full(len(kernel.RESULT_COLUMNS), np.nan)
        kernel._position(t, bid, ask, idx, entry, arm, effective, latency, cfg["fee"], gap, raw)
        result = dict(zip(kernel.RESULT_COLUMNS, raw))
        row.update(status=kernel.STATUS_NAMES[int(result["status"])],
                   reason=kernel.REASON_NAMES[int(result["reason"])], entry_ns=entry)
        for name in ("hold_s", "net", "mae", "mfe", "giveback", "entry_price", "exit_price"):
            row[name] = result[name]
        if result["status"] != 1:
            break
        row["exit_ns"] = arm + int(result["exit_offset_ns"])
        arm = row["exit_ns"] + COOLDOWN_S*NS
    return attempts


def summarize_game(attempts, policy, risk, cfg):
    pnl = peak = adverse = drawdown = live_s = 0.
    n = 0
    status = "INELIGIBLE" if not attempts else "KNOWN"
    last = "NOT_ADMITTED"
    for row in attempts:
        last = row["reason"]
        if row["status"] == "UNKNOWN":
            status = "UNKNOWN"
            break
        if row["status"] != "COMPLETE":
            break
        # Subtract the round-trip fee from both liquidation marks on entry.
        # Original kernel MAE/MFE are measured from zero. If all marks are
        # negative the clamped zero MFE cannot exceed the previous flat peak.
        low = pnl - cfg["fee"] - row["mae"]
        high = pnl - cfg["fee"] + row["mfe"]
        adverse = max(adverse, -low)
        drawdown = max(drawdown, peak-low, row["giveback"])
        peak = max(peak, high)
        pnl += row["net"]
        n += 1
        live_s += row["hold_s"]
        if policy == "FIRST_ONLY" or (policy == "STOP_AFTER_FIRST_LOSS" and row["net"] < -1e-8):
            last = "FIRST_FILLED" if policy == "FIRST_ONLY" else "FIRST_LOSS"
            break
    known = status == "KNOWN"
    values = dict(status=status, end_reason=last, completed_trades=n,
                  game_net=pnl if known else np.nan, game_mae=adverse if known else np.nan,
                  game_drawdown=drawdown if known else np.nan, live_s=live_s if known else np.nan)
    for grade in ("strict", "favorable"):
        rule = cfg[grade]
        if grade == "strict":
            gain = round(pnl,8) >= round(risk*rule["min_net_R"],8)
        else:
            gain = round(pnl,8) > round(risk*rule["min_net_exclusive_R"],8)
        values[grade+"_ok"] = (bool(n and gain and round(adverse,8) <= round(rule["max_mae_R"]*risk,8)
                                   and round(drawdown,8) <= round(rule["max_giveback_R"]*risk,8))
                               if known else None)
    return values


def admission_for(day, epoch):
    def check(arm):
        i = np.searchsorted(day.admission_ns, arm, "right")-1
        if i < 0 or arm-day.admission_ns[i] > 2*NS or day.admission_epoch[i] != epoch:
            return None
        return bool(day.admission_ok[i])
    return check


def build(base, out):
    out.mkdir(parents=True, exist_ok=False)
    rec = json.loads((base/"receipt.json").read_text(encoding="utf-8"))
    cfg = json.loads((base/"config.json").read_text(encoding="utf-8"))
    plans = repeat_menu(pd.read_parquet(base/"plans.parquet"))
    plans.to_parquet(out/"plans.parquet", index=False)
    receipt = dict(status="BUILDING", dates=rec["dates"], upstream_source_code=rec["source_code"],
                   source_code={name:sha256(Path(__file__).with_name(name))
                                for name in ("kernel.py","repeat.py","episodes.py")},
                   game_s=GAME_S, lookback_s=LOOKBACK_S, grid_s=GRID_S, cooldown_s=COOLDOWN_S,
                   fee=cfg["fee"], days=[])
    dump(out/"receipt.json",receipt)
    games, ledger = [], []
    for date in rec["dates"]:
        day = episodes.load_native(date, cfg["max_gap_s"])
        origins = episodes.make_origins(day, (LOOKBACK_S,), GRID_S, cfg["start_utc"], cfg["end_utc"])
        changes = np.flatnonzero(np.diff(day.segment)) + 1
        slices = {int(day.segment[i]):slice(i,j) for i,j in zip(np.r_[0,changes],np.r_[changes,len(day.t_ns)])
                  if day.segment[i] >= 0}
        for o in origins.itertuples(index=False):
            eligible = bool(o.eligible and o.width >= cfg["minimum_width"])
            why = o.admission_reason if not o.eligible or eligible else "BELOW_MIN_WIDTH"
            common = dict(date=date, split="train" if date < cfg["validation_start"] else "validation",
                          decision_ns=o.decision_ns, observed_iterations=o.iterations,
                          lower=o.lower, upper=o.upper, admission=why)
            if eligible:
                sl = slices[o.segment]
                allow = admission_for(day, day.epoch[o.quote_index])
            risk = max(cfg["risk_floor"], o.width*cfg["width_risk_fraction"]) if eligible else np.nan
            for p in plans.itertuples(index=False):
                identity = {**common,"plan_id":p.plan_id}
                attempts = []
                if eligible:
                    fixed = levels(p,o.lower,o.upper,cfg)
                    attempts = replay_game(day.t_ns[sl],day.bid[sl],day.ask[sl],int(o.decision_ns),
                                           fixed,cfg,allow)
                    ledger.extend({**identity,**r} for r in attempts)
                for policy in POLICIES:
                    games.append({**identity,"policy":policy,"risk_unit":risk,
                                  **summarize_game(attempts,policy,risk,cfg)})
        receipt["days"].append(dict(date=date, symbol=day.symbol, source_sha256=day.source_sha256,
                                    origins=len(origins)))
        print(date, len(games), len(ledger),flush=True)
    games = pd.DataFrame(games)
    for col in ("strict_ok","favorable_ok"):
        games[col] = games[col].astype("boolean")
    trades = pd.DataFrame(ledger)
    games.to_parquet(out/"games.parquet", index=False)
    trades.to_parquet(out/"attempts.parquet", index=False)
    games["known"] = games.status.eq("KNOWN")
    games["unknown"] = games.status.eq("UNKNOWN")
    games["ineligible"] = games.status.eq("INELIGIBLE")
    games["active_known"] = games.known & games.completed_trades.gt(0)
    games["repeat_known"] = games.known & games.completed_trades.gt(1)
    groups = games.groupby(["split","plan_id","policy"],sort=True)
    summary = groups.agg(scheduled=("status","size"),known=("known","sum"),unknown=("unknown","sum"),
                         ineligible=("ineligible","sum"),active=("active_known","sum"),
                         multiple=("repeat_known","sum"),strict=("strict_ok","sum"),
                         favorable=("favorable_ok","sum"),mean_net_known=("game_net","mean"),
                         total_net_known=("game_net",lambda x:x.sum(min_count=1)))
    summary.to_csv(out/"summary.csv")
    receipt["sha256"] = {name:sha256(out/name) for name in
                          ("plans.parquet","games.parquet","attempts.parquet","summary.csv")}
    receipt.update(status="BUILT",game_rows=len(games),attempt_rows=len(trades))
    dump(out/"receipt.json",receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    build(args.base,args.out)
