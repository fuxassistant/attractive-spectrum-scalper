"""Blind prefix and separate executable outcome for a fixed sample of retest decisions."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.trader_learning_study.protection.paths import parent

SOURCE = ROOT / "research_results/entry_retest_study"
OUT = SOURCE / "visual"
NS = 10**9
LATENCY = NS // 10


def utc(n):
    return pd.Timestamp(int(n), unit="ns", tz="UTC").isoformat() if n >= 0 else None


def number(value):
    return float(value) if np.isfinite(value) else None


def select_cases(paths, predictions, ledger):
    actions = predictions.pivot(index="origin_id", columns="policy", values="close")
    scores = predictions.query("policy == 'tree_retest'").set_index("origin_id").score
    admitted = ledger.query("policy == 'tree_retest'").origin_id
    rows = paths.set_index("origin_id", verify_integrity=True)
    rows = rows.loc[rows.index.isin(admitted) & rows.retest_ns.ge(0)].join(actions).join(scores)
    rows = rows[rows.score.notna()].sort_values(["retest_ns"])
    rows["delta"] = (rows.cash_close - rows.cash_base).round(8)
    paired = rows.dropna(subset=["delta"])
    case_ids = {}
    absent = []

    def take(label, candidates):
        pool = candidates.loc[~candidates.index.isin(case_ids)]
        if len(pool):
            case_ids[pool.index[0]] = label
        else:
            absent.append(label)

    take("largest_close_minus_hold", paired.sort_values("delta", ascending=False, kind="stable"))
    take("smallest_close_minus_hold", paired.sort_values("delta", kind="stable"))
    take("nearest_median", paired.iloc[(paired.delta - paired.delta.median()).abs().argsort()])
    take("first_tree_fast_disagreement", paired[paired.tree_retest != paired.fast_rule])
    take("first_incomplete_pair", rows[rows.delta.isna()])
    signs = set(rows.loc[list(case_ids)].side_actual)
    if len(signs) == 1:
        take("opposite_side", rows[~rows.side_actual.isin(signs)])
    elif len(case_ids) < 6:
        take("first_tree_early_retest_disagreement", paired[paired.tree_retest != paired.tree_early])
    anonymous_order = sorted(case_ids, key=lambda i: hashlib.sha256(str(i).encode()).digest())
    return rows.loc[anonymous_order].assign(selection=[case_ids[i] for i in anonymous_order]), absent


def data_for_case(row, archive, catalog):
    lo, hi = archive.session_hours.session_bounds_ns(row.date)
    quote = pq.read_table(Path(catalog[row.utc_date][0]["market"]) / "quotes.parquet",
                          columns=[*archive.QCOL, "bid_size", "ask_size"],
                          filters=[("available_ns", ">=", lo), ("available_ns", "<", hi)])
    q = {c: quote[c].to_numpy() for c in quote.column_names}
    distinct = np.r_[np.diff(q["available_ns"]) != 0, True]
    q = {k: a[distinct] for k, a in q.items()}
    a, b = next((a, b) for a, b in archive.runs(q) if q["available_ns"][a] == row.segment_start)
    t = q["available_ns"][a:b]
    bid, ask = q["bid_nano"][a:b], q["ask_nano"][a:b]
    entry_idx = t.searchsorted(row.entry_ns, "right") - 1
    assert entry_idx >= 0
    entry = (ask if row.side_actual == 1 else bid)[entry_idx]
    np.testing.assert_allclose(entry/NS, row.entry_price, atol=1e-7, rtol=0)
    liquidate = bid if row.side_actual == 1 else ask
    mark = row.side_actual * (liquidate.astype(np.int64) - entry) / NS
    first = t.searchsorted(row.decision_ns)
    last = t.searchsorted(row.retest_ns)
    assert t[first] == row.decision_ns and t[last] == row.retest_ns and first < last
    assert mark[first] > 0 and np.flatnonzero(mark[first:last+1] <= 0)[0] == last - first
    if row.exit_close >= 0:
        assert row.exit_close == row.retest_ns + LATENCY
        j = t.searchsorted(row.exit_close, "right") - 1
        np.testing.assert_allclose(mark[j], row.cash_close, atol=1e-7)
    if row.exit_base >= 0:
        j = t.searchsorted(row.exit_base, "right") - 1
        np.testing.assert_allclose(mark[j], row.cash_base, atol=1e-7)
    trades = pq.read_table(archive.replay.TRADES / "trades" / (row.utc_date + ".parquet"),
                           columns=["ts_recv", "size", "side"],
                           filters=[("ts_recv", ">", int(row.decision_ns)), ("ts_recv", "<", int(row.retest_ns))])
    assert trades["size"].to_numpy().sum() == row.rt_trade_volume
    top = dict(bid=int(bid[last])/NS, ask=int(ask[last])/NS, bid_size=int(q["bid_size"][a+last]),
               ask_size=int(q["ask_size"][a+last]))
    return t, mark, (ask-bid)/NS, liquidate/NS, trades, top


def segment(t, series, lower, upper):
    """Render exactly the as-of prefix even when a boundary falls between publications."""
    left = t.searchsorted(lower, "right") - 1
    right = t.searchsorted(upper, "right")
    assert left >= 0 and right > left
    return np.r_[lower, t[left+1:right], upper], np.r_[series[left:right], series[right-1]]


def draw(key, row, values, future):
    t, mark, spread, _, trades, _ = values
    entry, early, now = row.entry_ns, row.decision_ns, row.retest_ns
    right = now
    if future:
        right = row.exit_base if row.exit_base >= 0 else min(t[-1], row.entry_ns + 900*NS + LATENCY)
        right = max(right, row.exit_close)
    assert now <= right <= t[-1]
    scale = 1000 if now - early < NS else 1
    unit = "мс" if scale == 1000 else "с"
    elapsed = (now-early)/NS*scale
    tx = trades["ts_recv"].to_numpy()
    qty = trades["size"].to_numpy()
    signed = trades["side"].to_numpy()
    fig = plt.figure(figsize=(11, 7.2), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.75, 1.25, 1.08])
    path = fig.add_subplot(grid[0, :])
    zoom = fig.add_subplot(grid[1, 0])
    spr = fig.add_subplot(grid[1, 1])
    bars = fig.add_subplot(grid[2, :])
    for axis in [path, zoom, spr, bars]:
        axis.grid(alpha=.16)
        axis.spines[["top", "right"]].set_visible(False)
    color = "#125b70"
    side = "LONG" if row.side_actual == 1 else "SHORT"
    fig.suptitle(f"{key}   GC   {side}     Вход {row.entry_price:,.2f}     {utc(entry)[:19].replace('T',' ')} UTC",
                 fontsize=14, fontweight="bold", ha="left", x=.06)
    x, y = segment(t, mark, entry, right)
    path.step((x-entry)/NS, y, where="post", color=color, lw=1.2)
    path.axhline(0, lw=1, color="#38414a")
    path.axhline(2, ls=":", lw=.8, color="#71848c")
    path.axvline((early-entry)/NS, color="#957245", ls=":", label="Первый откат")
    path.axvline((now-entry)/NS, color="#8f420e", ls="--", label="Ретест / решение")
    if future:
        for name, mat, cash, style in [("HOLD", row.exit_base, row.cash_base, "s"),
                                       ("CLOSE", row.exit_close, row.cash_close, "D")]:
            if mat >= 0:
                path.plot((mat-entry)/NS, cash, style, ms=6, label=f"{name}  {cash:+.2f}")
            else:
                path.plot([], [], style, ms=6, color="#888", label=f"{name}  UNKNOWN")
    path.set(xlabel="Секунды от входа", ylabel="Отметка ликвидации\nUSD/oz")
    path.legend(frameon=False, fontsize=8.5, loc="best", ncol=3)
    for ax, series, title, ink in [(zoom, mark, "Ход от отката до ретеста", color),
                                   (spr, spread, "Спред на том же участке", "#746941")]:
        x, y = segment(t, series, early, now)
        step_x = (x-early)/NS*scale
        ax.step(step_x, y, where="post", lw=1.15, color=ink)
        ax.plot(step_x[-1], y[-1], "o", color="#8f420e", ms=4)
        ax.set(xlabel=f"{unit} после первого отката", ylabel="USD/oz")
        ax.set_title(title, loc="left", fontsize=11)
        ax.margins(x=.015)
    zoom.axhline(0, color="#38414a", lw=.7)
    # Show received trade volume, preserving side-unknown trades as their own category.
    edges = np.linspace(0, elapsed, 31)
    direction = row.side_actual*np.select([signed == 66, signed == 65], [1, -1], default=0)
    for flag, sign, ink, name in [(1, 1, "#287964", "По позиции"), (-1, -1, "#a55146", "Против позиции"),
                                  (0, 1, "#939da4", "Сторона неизвестна")]:
        mask = direction == flag
        counts, _ = np.histogram((tx[mask]-early)/NS*scale, bins=edges, weights=qty[mask])
        if flag != 0 or np.any(counts):
            bars.bar((edges[:-1]+edges[1:])/2, sign*counts, width=elapsed/31, color=ink, label=name,
                     alpha=.75 if flag == 0 else .9)
    bars.axhline(0, color="#38414a", lw=.7)
    bars.legend(loc="best", fontsize=8.5, frameon=False, ncol=3)
    bars.set(xlabel=f"{unit} после первого отката", ylabel="Контракты")
    bars.set_title("Исполненные сделки, полученные между откатом и ретестом", loc="left", fontsize=11)
    phase = "outcome" if future else "prefix"
    fig.savefig(OUT / phase / (key+".png"), dpi=135, facecolor="white")
    plt.close(fig)


def main():
    for s in ["prefix", "outcome"]:
        (OUT/s).mkdir(parents=True, exist_ok=True)
    paths = pd.read_parquet(SOURCE/"paths.parquet")
    models = pd.read_parquet(SOURCE/"policy/predictions.parquet")
    ledger = pd.read_parquet(SOURCE/"policy/ledger.parquet")
    selected, absent = select_cases(paths, models, ledger)
    archive = parent.historical.archive
    catalog = archive.replay.source_catalog()
    prefixes, revealed = [], []
    for n, row in enumerate(selected.itertuples(), 1):
        key = f"c{n:02d}"
        data = data_for_case(row, archive, catalog)
        t, marks, spreads, liquidation, trades, top = data
        for future in [False, True]:
            draw(key, row, data, future)
        i = t.searchsorted(row.retest_ns)
        first = t.searchsorted(row.decision_ns)
        prefixes.append(dict(case_id=key, side="LONG" if row.side_actual == 1 else "SHORT",
            decision_second=int(row.retest_ns//NS%86400), decision_utc=utc(row.retest_ns),
            entry_utc=utc(row.entry_ns), pullback_utc=utc(row.decision_ns), entry_price=row.entry_price,
            retest_mark=float(marks[i]), retest_spread=float(spreads[i]), retest_bbo=top,
            plot=f"prefix/{key}.png",
            quote_updates_after_pullback=int(i-first), contracts_after_pullback=int(trades["size"].to_numpy().sum()),
            support="Непрерывный сегмент нативных котировок; справа показано последнее состояние на момент решения. Нулевая корзина сделок означает ноль полученных контрактов.",
            action_contract="HOLD оставляет базовый выход на встречном Re500 либо таймере. CLOSE запускает рыночный выход на ретесте; использована сторона BBO по состоянию на +100 мс, комиссия ноль. Одна единица. Отдельные фиксированные R и ценовой TP в исходной механике отсутствуют."))
        def fill(n):
            return float(liquidation[t.searchsorted(n, "right")-1]) if n >= 0 else None
        revealed.append(dict(case_id=key, origin_id=int(row.Index), selection=row.selection,
            side=prefixes[-1]["side"], entry_price=row.entry_price,
            contract=row.symbol, source_utc_date=row.utc_date, support_start=utc(t[0]), support_end=utc(t[-1]),
            entry_ns=int(row.entry_ns), pullback_ns=int(row.decision_ns), decision_ns=int(row.retest_ns),
            decision_price=float(liquidation[i]), close_request_delay_ms=100, additional_fee=0,
            simple="CLOSE" if row.fast_rule else "HOLD", early_tree="CLOSE" if row.tree_early else "HOLD",
            full_tree="CLOSE" if row.tree_retest else "HOLD", full_score=number(row.score),
            close_exit=utc(row.exit_close), hold_exit=utc(row.exit_base), close_fill=fill(row.exit_close),
            hold_fill=fill(row.exit_base), cash_close=number(row.cash_close), cash_hold=number(row.cash_base),
            difference=number(row.delta), plot=f"outcome/{key}.png"))
    (OUT/"prefix_cases.json").write_text(json.dumps({"cases":prefixes}, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT/"reveal.json").write_text(json.dumps({"cases":revealed,"absent_categories":absent},
                                               indent=2, ensure_ascii=False), encoding="utf-8")
    files = [SOURCE/"paths.parquet", SOURCE/"policy/predictions.parquet", SOURCE/"policy/ledger.parquet",
             OUT/"prefix_cases.json", OUT/"reveal.json"]
    for phase in ["prefix", "outcome"]:
        files.extend(OUT/phase/(r["case_id"]+".png") for r in prefixes)
    hashes = {f.relative_to(SOURCE).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (OUT/"case_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(len(prefixes), OUT/"prefix_cases.json", flush=True)


if __name__ == "__main__":
    main()
