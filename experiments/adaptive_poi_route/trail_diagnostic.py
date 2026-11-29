"""Audit sequential GC trailing exits and draw two predetermined examples from native BBO."""
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .learn import week_interval
from .visual import DATA, dt, price_trace

TRAIL = "trail_edge_session"
EDGE = "edge_clock"


def source():
    x = pd.read_parquet(DATA / "candidates.parquet").set_index("candidate_id")
    y = pd.read_parquet(DATA / "outcomes.parquet")
    ledger = pd.read_parquet(DATA / "account_ledger.parquet")
    ledger = ledger[ledger.policy.isin([TRAIL, EDGE]) & ledger.policy.eq(ledger.arm)]
    deals = ledger[["policy", "candidate_id"]].merge(y, on="candidate_id")
    return x, y, deals[deals.policy.eq(deals.arm)]


def cases(live):
    known = live[live.known & live.policy.eq(TRAIL)].sort_values(["signal_ns", "candidate_id"])
    trailing = known[known.status.eq("TRAIL")]
    cents = trailing.pnl.mul(100).round()
    return {known.loc[known.pnl.mul(100).round().idxmax(), "candidate_id"]: "Максимум по счёту",
            trailing.loc[(cents - cents.median()).abs().idxmin(), "candidate_id"]:
                "Медианный выход по плавающему стопу"}


def selected_order(selected):
    return sorted(selected, key=lambda k: hashlib.sha256(("trail review|" + k).encode()).digest())


def independent_path(data, row):
    """Vectorized barriers use running executable peaks, with activation after each quote."""
    raw, t, bid, ask, seg = data
    s = int(row.side)
    arrival = row.signal_ns + LAT
    i = index_at(raw, t, seg, arrival)
    last = int(t.searchsorted(row.close_ns))
    assert i >= 0 and i < last
    broken = np.flatnonzero(seg[i:last] != seg[i])
    if len(broken):
        last = i + int(broken[0])
    entry = (ask if s > 0 else bid)[i] / 10.
    initial = row.edge - s * row.guard_distance
    risk = max(0., s * (entry - initial))
    gap = max(row.spread, row.median_minute_range)
    times = np.maximum(arrival, t[i:last])
    liq = (bid if s > 0 else ask) / 10.
    path = s * (liq[i:last] - entry)
    high = np.maximum.accumulate(np.maximum(0., path))
    pre = s * (initial - entry)
    after = np.where(high >= risk, np.maximum(np.maximum(0., high - gap), pre), pre)
    before = np.r_[pre, after[:-1]]
    touch = np.flatnonzero(path - before <= 1.e-8)
    if len(touch):
        j = int(touch[0]); trigger = int(times[j])
        final = entry + s * before[j]
        barrier_t = np.r_[times[:j], trigger]
        barrier = np.r_[entry + s * after[:j], final]
    else:
        assert not len(broken)
        trigger = int(row.close_ns); final = entry + s * after[-1]
        barrier_t = np.r_[times, trigger]; barrier = np.r_[entry + s * after, final]
    exit_ns = trigger + LAT
    out = index_at(raw, t, seg, exit_ns)
    assert out >= i and seg[out] == seg[i]
    gain = s * (liq[i:out+1] - entry)
    mark = float(liq[index_at(raw, t, seg, trigger)])
    activated = np.flatnonzero((times < trigger) & (high >= risk))
    return dict(entry_ns=int(arrival), entry_px=float(entry), trigger_ns=trigger, exit_ns=int(exit_ns),
                exit_px=float(liq[out]), final_stop_px=float(final), stop_px=float(initial),
                mfe=float(max(0., np.max(gain))), mae=float(max(0., -np.min(gain))),
                trigger_px=mark, risk=float(risk), trail_gap=float(gap),
                activated_ns=int(times[activated[0]]) if len(activated) else None,
                barrier_t=barrier_t, barrier=barrier)


def render(x, live, reveal):
    selected = cases(live)
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained")
    receipts = []
    for n, (cid, ax) in enumerate(zip(selected_order(selected), axs, strict=True), 1):
        row = x.loc[cid]
        data = tape(row.day)
        raw, t, b, a, seg = data
        s = int(row.side)
        at = int(row.signal_ns + LAT)
        i = index_at(raw, t, seg, at)
        entry = (a if s > 0 else b)[i] / 10.
        liq = (b if s > 0 else a) / 10.
        initial = row.edge - s * row.guard_distance
        left = at - 5 * 60 * NS
        right = at
        rec = dict(case_id=f"t{n}", side="LONG" if s > 0 else "SHORT", day=row.day,
                   decision_second=int((at // NS) % 86400), entry_ns=int(at), entry_px=entry,
                   initial_stop=initial, edge=row.edge)
        if reveal:
            path = independent_path(data, row)
            truth = live[live.policy.eq(TRAIL) & live.candidate_id.eq(cid)].iloc[0]
            for col in ("entry_ns", "trigger_ns", "exit_ns"):
                assert path[col] == truth[col], (cid, col)
            for col in ("entry_px", "exit_px", "stop_px", "final_stop_px", "mfe", "mae"):
                np.testing.assert_allclose(path[col], truth[col], rtol=0., atol=1.e-8)
            elapsed = (path["exit_ns"] - at) / NS
            right = path["exit_ns"]
            left = at - min(3 * 60, max(12, elapsed * .18)) * NS
            time, stops = path.pop("barrier_t"), path.pop("barrier")
            change = np.r_[True, np.diff(stops) != 0]
            ax.step(dt(np.r_[at, time[change], right]), np.r_[initial, stops[change], stops[-1]],
                    where="post", lw=1.7, color="#a94227", label="Действующий стоп", zorder=4)
            ax.scatter(dt(path["trigger_ns"]), path["trigger_px"], marker="x", color="#a94227",
                       s=62, lw=1.7, zorder=5, label="Срабатывание")
            ax.scatter(dt(right), path["exit_px"], facecolors="none", edgecolors="#20222d",
                       s=90, lw=1.3, zorder=6, label="Выход через 100 мс")
            edge = live[live.policy.eq(EDGE) & live.candidate_id.eq(cid)].iloc[0]
            rec.update(candidate_id=cid, selection=selected[cid], pnl=truth.pnl,
                       edge_pnl=edge.pnl, edge_exit_px=edge.exit_px, edge_status=edge.status, **path)
            ax.set_title(f"{selected[cid]}   ·   {row.day}   ·   {rec['side']}   ·   "
                         f"итог {truth.pnl:+.2f}   /   MFE {truth.mfe:.2f} USD/oz",
                         loc="left", fontsize=11, fontweight="bold")
        else:
            ax.hlines(initial, dt(left), dt(right), color="#a94227", lw=1.6, label="Исходный стоп")
            ax.set_title(f"{rec['case_id']}   ·   {row.day}   ·   {rec['side']}   ·   "
                         f"вход {entry:.2f}   ·   защита {initial:.2f}", loc="left", fontsize=11)
        mask = (seg == seg[i]) & (t <= right)
        price_trace(ax, t[mask], liq[mask], left, right, "#1d4361")
        ax.plot([], [], color="#1d4361", lw=1.2, label="Bid для LONG / ask для SHORT")
        ax.axhline(row.edge, color="#998045", lw=.9, ls="--", label="Ночной край")
        ax.scatter(dt(at), entry, marker="D", s=32, color="#3a7751", zorder=5, label="Вход")
        ax.set_xlim(dt(int(left)), dt(int(right + max(1., (right-left)/NS*.045)*NS)))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(axis="both", alpha=.18)
        ax.set_ylabel("USD за унцию")
        ax.legend(loc="best", ncol=3 if reveal else 2, fontsize=7, framealpha=.84)
        receipts.append(rec)
    axs[-1].set_xlabel("Время UTC")
    fig.suptitle("Сопровождение позиции по исполнимой котировке" if reveal else
                 "Исполнимая сторона перед открытием и исходная защита", fontsize=14)
    base = "trail_cases" if reveal else "trail_prefix"
    fig.savefig(DATA / (base + ".png"), dpi=150)
    plt.close(fig)
    (DATA / (base + ".json")).write_text(json.dumps({"cases": receipts}, ensure_ascii=False,
                                                       indent=2, allow_nan=False), encoding="utf8")


def summary(x, y, deals):
    test = x[x.split.eq("test")]
    live = deals[deals.split.eq("test")].copy()
    live["minutes"] = (live.exit_ns - live.entry_ns) / (60 * NS)
    live["giveback"] = live.mfe - live.pnl
    live["gross_win"] = live.pnl.clip(lower=0.)
    live["gross_loss"] = live.pnl.clip(upper=0.)
    live["wins"] = live.pnl > 1.e-8
    live["flat"] = live.pnl.abs() < 1.e-8
    live["losses"] = live.pnl < -1.e-8
    known = live[live.known]
    by_status = known.groupby(["policy", "status"]).agg(
        trades=("pnl", "size"), wins=("wins", "sum"), flat=("flat", "sum"), losses=("losses", "sum"),
        pnl=("pnl", "sum"), gross_win=("gross_win", "sum"), gross_loss=("gross_loss", "sum"),
        holding_min_median=("minutes", "median"), holding_min_p90=("minutes", lambda s:s.quantile(.9)),
        mfe_median=("mfe", "median"), giveback_median=("giveback", "median"),
        giveback_p90=("giveback", lambda s:s.quantile(.9)))
    by_status.to_csv(DATA / "trail_by_reason.csv")
    info = {}
    for arm in (TRAIL, EDGE):
        g = known[known.policy.eq(arm)]
        submitted = live[live.policy.eq(arm)]
        pre = deals[deals.known & deals.split.eq("train") & deals.policy.eq(arm)]
        cutoff = pre.mfe.quantile(.90)
        high = g[g.mfe >= cutoff]
        day = g.groupby("day").pnl.sum().sort_values(ascending=False)
        info[arm] = dict(candidates=len(test), submitted=len(submitted),
            blocked=len(test) - len(submitted), unknown=len(submitted)-len(g),
            pnl=g.pnl.sum(), gross_win=g.gross_win.sum(), gross_loss=g.gross_loss.sum(),
            wins=int(g.wins.sum()), flat=int(g.flat.sum()), losses=int(g.losses.sum()),
            hold_min_q10_median_q90_max=g.minutes.quantile([.1,.5,.9,1.]).to_list(),
            held_over_15min=int((g.minutes > 15.).sum()), pnl_over_15min=g.loc[g.minutes>15., "pnl"].sum(),
            giveback_median=g.giveback.median(), profitable_giveback_median=g[g.wins].giveback.median(),
            large_train_mfe_q90=cutoff, large_count=len(high), large_pnl=high.pnl.sum(),
            remaining_pnl=g.loc[g.mfe<cutoff, "pnl"].sum(), largest_win=g.pnl.max(),
            top3_day_net=day.head(3).sum(), remaining_day_net=day.iloc[3:].sum())
    paired = y[y.split.eq("test") & y.known & y.arm.isin([TRAIL, EDGE])].pivot(
        index="candidate_id", columns="arm", values="pnl").dropna()
    diff = paired[TRAIL]-paired[EDGE]
    info["all_matched_candidates"] = dict(n=len(diff), trail_pnl=paired[TRAIL].sum(), edge_pnl=paired[EDGE].sum(),
        delta=diff.sum(), better=int((diff>1.e-8).sum()), equal=int((diff.abs()<1.e-8).sum()),
        worse=int((diff< -1.e-8).sum()))
    common = set(known.loc[known.policy.eq(TRAIL),"candidate_id"]) & set(known.loc[known.policy.eq(EDGE),"candidate_id"])
    info["same_actual_openings"] = dict(n=len(common), delta=diff.reindex(sorted(common)).sum())
    daily = pd.read_csv(DATA/"account_daily.csv")
    calendar = daily[daily.split.eq("test") & daily.policy.isin([TRAIL, EDGE])].pivot(
        index="day",columns="policy",values="net")
    calendar_delta = (calendar[TRAIL]-calendar[EDGE]).dropna()
    lo, hi, nw = week_interval(calendar_delta)
    info["paired_calendar_days"] = dict(complete=len(calendar_delta), weeks=nw,
        mean_delta=calendar_delta.mean(), low95_mean_delta=lo, high95_mean_delta=hi,
        better=int((calendar_delta>1.e-8).sum()), worse=int((calendar_delta< -1.e-8).sum()))
    for arm in (TRAIL, EDGE):
        lo, hi, nw = week_interval(calendar[arm])
        info[arm].update(weeks=nw, mean_complete_day=calendar[arm].mean(),
                         low95_mean=lo, high95_mean=hi)
    trail = known[known.policy.eq(TRAIL)].copy()
    trail["risk"] = trail.side*(trail.entry_px-trail.stop_px)
    info["trail_initial_risk_q50_q90_q99_max"] = trail.risk.quantile([.5,.9,.99,1.]).to_list()
    timeouts = trail.loc[trail.status.eq("TIME"),
                         ["candidate_id","entry_px","stop_px","final_stop_px","risk","mfe","mae","pnl","minutes"]]
    info["trail_session_closes"] = timeouts.to_dict("records")
    (DATA/"trail_statistics.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
                                              encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prefix", "reveal"))
    phase = parser.parse_args().phase
    x, y, deals = source()
    render(x, deals[deals.split.eq("test")], phase == "reveal")
    if phase == "reveal":
        summary(x, y, deals)
