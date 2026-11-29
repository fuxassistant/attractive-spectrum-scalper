"""GC price-local quote, spread and trade activity on published Renko clocks."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research_results/poi_stall_transfer/map"
OUT = ROOT / "research_results/brick_activity_map"
NS = 10**9
TICK = NS // 10
BAND = NS // 2
START = pd.Timestamp("2026-09-23 13:30Z")
END = START + pd.Timedelta(minutes=30)
QCOL = ["available_ns", "bid_nano", "ask_nano", "valid", "seg"]


def scan(start, end, name, field, cols=None):
    parts = []
    for day in pd.date_range(start.normalize(), end.normalize(), freq="D"):
        if day == end and start < end:
            continue
        path = SOURCE / str(day.date()) / (name + ".parquet")
        parts.append(pd.read_parquet(path, columns=cols, filters=[
            (field, ">=", start.value), (field, "<=", end.value)]))
    return pd.concat(parts, ignore_index=True)


def events(start, end):
    # Five extra seconds only supply the left quote at hourly chunk boundaries.
    q = scan(start - pd.Timedelta(seconds=5), end, "quotes", "available_ns", QCOL)
    t, bid, ask, valid, seg = (q[c].to_numpy() for c in QCOL)
    assert (np.diff(t) > 0).all()
    mid = (bid + ask) // 2
    spread = (ask - bid) // TICK
    dt = np.diff(t)
    keep = (valid[1:] & valid[:-1] & (seg[:-1] == seg[1:]) &
            (t[1:] > start.value) & (dt <= 5 * NS))
    # Across UTC file boundaries a segmented stream restarts.
    keep &= t[:-1] // (86400 * NS) == t[1:] // (86400 * NS)
    ds = np.diff(spread)
    dm = np.diff(mid)
    quotes = pd.DataFrame(dict(
        t=t[1:][keep], left=t[:-1][keep], band=(mid[:-1] // BAND)[keep],
        dwell_ns=dt[keep], moves=(dm != 0)[keep].astype(int),
        joint_move=(np.logical_and(dm != 0, ds != 0))[keep].astype(int),
        widen=(ds > 0)[keep].astype(int), narrow=(ds < 0)[keep].astype(int),
        bid_moves=(np.diff(bid) != 0)[keep].astype(int),
        ask_moves=(np.diff(ask) != 0)[keep].astype(int),
        spread_tick_ns=(dt * spread[:-1])[keep], wide_ns=(dt * (spread[:-1] >= 4))[keep],
        net_nano=dm[keep], path_nano=np.abs(dm[keep])))
    tr = scan(start - pd.Timedelta(seconds=5), end, "trades", "ts_recv")
    assert tr.ts_recv.is_monotonic_increasing
    # Multiple prints at one receipt have one last observed price for this count.
    last = tr.loc[~tr.ts_recv.duplicated(keep="last")]
    pair = last.ts_recv.diff().le(5 * NS) & last.ts_recv.floordiv(86400 * NS).diff().eq(0)
    trade_moves = pd.Series(0, index=tr.index, dtype="int64")
    trade_moves.loc[last.index] = (pair & last.price.ne(last.price.shift())).astype(int)
    trades = pd.DataFrame(dict(t=tr.ts_recv, band=np.rint(tr.price * NS).astype("int64") // BAND,
                               prints=1, contracts=tr["size"], trade_price_moves=trade_moves))
    return quotes, trades.loc[tr.ts_recv.gt(start.value)]


def aggregate(quotes, trades, keys):
    q = quotes.drop(columns=["left", "t"]).groupby(keys).sum()
    tr = trades.drop(columns="t").groupby(keys).sum()
    return q.join(tr, how="outer").fillna(0).astype("int64")


def measures(frame):
    f = frame.copy()
    seconds = f.dwell_ns.where(f.dwell_ns > 0) / NS
    f["seconds"] = f.dwell_ns / NS
    f["mid_per_s"] = f.moves / seconds
    f["spread_changes_per_s"] = (f.widen + f.narrow) / seconds
    f["mean_spread_ticks"] = f.spread_tick_ns / (seconds * NS)
    f["contracts_per_s"] = f.contracts / seconds
    f["trade_price_moves_per_s"] = f.trade_price_moves / seconds
    f["wide_share"] = f.wide_ns / (seconds * NS)
    f["direction_efficiency"] = f.net_nano.abs() / f.path_nano.where(f.path_nano > 0)
    f["net_ticks_per_100_contracts"] = 100 * f.net_nano / TICK / f.contracts.where(
        (f.contracts > 0) & seconds.notna())
    return f


def brick_tables(quotes, trades, bricks):
    cells, packets = [], []
    for (scale, seg), group in bricks.groupby(["sc", "seg"]):
        if len(group) < 2:
            continue
        ends = group.t.to_numpy()
        assert (np.diff(ends) > 0).all() and seg >= 0
        source = []
        for frame in (quotes, trades):
            part = frame.loc[frame.t.gt(ends[0]) & frame.t.le(ends[-1])].copy()
            part["close_ns"] = ends[np.searchsorted(ends, part.t)]
            source.append(part)
        sums = aggregate(*source, ["close_ns", "band"])
        totals = sums.groupby(level=0).sum()
        meta = group.iloc[1:].set_index("t")[["px", "di", "batch"]].copy()
        meta.index.name = "close_ns"
        meta["open_ns"] = ends[:-1]
        p = measures(meta.join(totals))
        # Fail closed for this continuous pilot if any interval crosses a support break.
        np.testing.assert_array_equal(p.dwell_ns, np.diff(ends))
        assert p.contracts.sum() == source[1].contracts.sum()
        cells.append(measures(sums).reset_index().assign(scale=scale))
        packets.append(p.reset_index().assign(scale=scale))
    return pd.concat(cells, ignore_index=True), pd.concat(packets, ignore_index=True)


def background(start, end):
    pieces = []
    for left in pd.date_range(start, end, freq="h", inclusive="left"):
        q, tr = events(left, min(left + pd.Timedelta(hours=1), end))
        pieces.append(aggregate(q[q.left >= start.value], tr, ["band"]))
    return measures(pd.concat(pieces).groupby(level=0).sum())


def draw(cells, packets, history):
    p = packets[packets.scale.eq(100)].reset_index(drop=True)
    c = cells[cells.scale.eq(100)]
    lo, hi = int(c.band.min()), int(c.band.max())
    grid = np.arange(lo, hi + 1)
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(2, 2, width_ratios=[1.15, 2.7], sharey=True)
    for ax, field, title in zip(axes[:, 1], ["mid_per_s", "mean_spread_ticks"],
            ["Изменения midpoint в секунду", "Средний спред, тики GC"]):
        matrix = c.pivot(index="band", columns="close_ns", values=field).reindex(index=grid, columns=p.close_ns)
        support = c.pivot(index="band", columns="close_ns", values="seconds").reindex_like(matrix)
        shown = matrix.where(support >= 0.1)
        img = ax.imshow(shown, origin="lower", aspect="auto", interpolation="nearest",
                        extent=(-.5, len(p)-.5, lo*.5, (hi+1)*.5),
                        vmin=0, vmax=np.nanpercentile(shown, 97), cmap="viridis")
        ax.plot(np.arange(len(p)), p.px, lw=.65, color="tomato", label="Закрытие Renko")
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(img, ax=ax, shrink=.82, extend="max")
        ax.set_title(title)
        ax.set_xlabel("Последовательные публикации Renko 1 USD/oz")
    for ax, field, title in zip(axes[:, 0], ["mid_per_s", "mean_spread_ticks"],
                                ["Изменения midpoint / с", "Средний спред, тики"]):
        for label, h in history.items():
            values = h.reindex(grid)
            ax.plot(values[field].where(values.seconds >= 1), grid*.5+.25, label=label, lw=1.4)
        ax.set_title(title)
        ax.set_ylabel("Цена GCZ6, USD/oz")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle("GCZ6   |   23 сентября 2026, 13:30–14:00 UTC\n"
                 "Слева — история на 13:30. Справа — полосы по 0,50 внутри закрытых кирпичей.",
                 fontsize=15)
    fig.savefig(OUT / "atlas.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, sharey=True, layout="constrained")
    for ax, field, title, cmap in zip(axes,
            ["spread_changes_per_s", "trade_price_moves", "contracts", "net_ticks_per_100_contracts"],
            ["Сколько раз за секунду спред расширился или сузился",
             "Изменения цены последней сделки по публикациям, число",
             "Контракты по фактической цене сделки", "Вклад полосы в сдвиг midpoint, тики на 100 контрактов"],
            ["magma", "cividis", "viridis", "RdBu_r"]):
        matrix = c.pivot(index="band", columns="close_ns", values=field).reindex(index=grid, columns=p.close_ns)
        if field == "spread_changes_per_s":
            matrix = matrix.where(support >= .1)
        if field == "net_ticks_per_100_contracts":
            matrix = matrix.where((support >= .1) & (c.pivot(index="band", columns="close_ns",
                                      values="contracts").reindex_like(matrix) >= 5))
        limit = np.nanpercentile(np.abs(matrix), 97)
        signed = field == "net_ticks_per_100_contracts"
        img = ax.imshow(matrix, origin="lower", aspect="auto", interpolation="nearest", cmap=cmap,
                        extent=(-.5, len(p)-.5, lo*.5, (hi+1)*.5), vmin=-limit if signed else 0, vmax=limit)
        fig.colorbar(img, ax=ax, shrink=.85, extend="both" if signed else "max")
        ax.set_title(title)
        ax.set_ylabel("GCZ6, USD/oz")
    axes[-1].set_xlabel("Последовательные публикации Renko 1 USD/oz")
    fig.suptitle("Спред, объём и ход цены в тех же 92 интервалах", fontsize=15)
    fig.savefig(OUT / "spread_volume.png", dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q, tr = events(START, END)
    b = scan(START, END, "bricks", "t")
    assert b.seg.nunique() == 1
    c, p = brick_tables(q, tr, b)
    # Independent clock/volume/path checks on exact observed interval endpoints.
    native = scan(START, END, "quotes", "available_ns", QCOL).set_index("available_ns")
    mid = (native.bid_nano + native.ask_nano) // 2
    travel = mid.diff().abs().fillna(0).astype("int64").cumsum()
    for series, field in [(mid, "net_nano"), (travel, "path_nano")]:
        np.testing.assert_array_equal(series.loc[p.close_ns].to_numpy() -
                                      series.loc[p.open_ns].to_numpy(), p[field])
    qty = np.r_[0, tr.contracts.cumsum().to_numpy()]
    assert tr.t.is_monotonic_increasing
    np.testing.assert_array_equal(qty[tr.t.searchsorted(p.close_ns, "right")] -
                                  qty[tr.t.searchsorted(p.open_ns, "right")], p.contracts)
    cut = START + pd.Timedelta(minutes=15)
    a, z = events(START, cut)
    pc, pp = brick_tables(a, z, scan(START, cut, "bricks", "t"))
    for full, prefix in [(c, pc), (p, pp)]:
        pd.testing.assert_frame_equal(full[full.close_ns <= cut.value].reset_index(drop=True), prefix)
    # Query while all clocks are still forming, at the last observed quote before 13:45.
    now = int(a.t.iloc[-1])
    assert 0 <= cut.value - now <= NS
    partial_clocks = []
    for _, g in b[b.t <= now].groupby("sc"):
        last = g.iloc[[-1]]
        if last.t.iloc[0] == now:
            continue
        partial_clocks.extend([last, last.assign(t=now, px=np.nan, di=0, batch=0)])
    partial = pd.concat(partial_clocks)
    partial_cells, partial_packets = brick_tables(a, z, partial)
    partial_packets.rename(columns={"close_ns": "asof_ns"}).to_parquet(OUT / "forming_packets.parquet", index=False)
    partial_cells.rename(columns={"close_ns": "asof_ns"}).to_parquet(OUT / "forming_cells.parquet", index=False)
    history = {}
    for label, start, end in [
            ("Предыдущая сессия", "2026-09-21 22:00Z", "2026-09-22 21:00Z"),
            ("Сегодня до 13:30", "2026-09-22 22:00Z", START)]:
        h = background(pd.Timestamp(start), pd.Timestamp(end))
        history[label] = h
    draw(c, p, history)
    pd.concat(history, names=["window"]).to_parquet(OUT / "background.parquet")
    c.to_parquet(OUT / "brick_cells.parquet", index=False)
    p.to_parquet(OUT / "brick_packets.parquet", index=False)
    receipt = dict(prefix_packets=len(pp), prefix_cells=len(pc), packets=len(p), cells=len(c),
                   forming_packets=len(partial_packets), forming_asof_ns=now,
                   source="research_results/poi_stall_transfer/map",
                   sessions={label: float(h.seconds.sum()) for label, h in history.items()},
                   input_hashes={str(day): json.loads((SOURCE / str(day) / "market_receipt.json")
                               .read_text())["sha256"] for day in pd.date_range(
                               "2026-09-21", "2026-09-23").date})
    (OUT / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
    print(receipt)


if __name__ == "__main__":
    main()
