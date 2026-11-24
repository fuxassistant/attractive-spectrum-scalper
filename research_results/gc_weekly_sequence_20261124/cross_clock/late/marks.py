"""Native executable marks and a prefix-only state for the 15-minute management decision."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labels import NS, LATENCY, RUN, archive
sys.path.insert(0, str(RUN / "small_models"))
from assess import admit

HORIZONS = (15, 30, 45)


def slots():
    cols = ["origin_id", "signal_ns", "entry_ns", "date", "utc_date", "segment_start",
            "fold_id", "side", "scale", "confirmation", "priority", "session_bucket"]
    meta = pd.read_parquet(RUN / "small_bricks/meta.parquet", columns=cols)
    marks = pd.read_parquet(HERE.parent / "labels.parquet",
                            columns=["origin_id", "exit_5", "follow_5", "opp_5", "reverse_5",
                                     "alignment_5", "age_5"])
    source = meta.merge(marks, on="origin_id", validate="one_to_one")
    source = source.sort_values(["signal_ns", "priority", "origin_id"])
    pieces = []
    for _, bank in source.groupby(source.fold_id.ge(0)):
        selected = admit(bank.signal_ns.to_numpy(), bank.exit_5.to_numpy(), np.ones(len(bank), np.int8))
        pieces.append(bank.loc[selected])
    out = pd.concat(pieces, ignore_index=True)
    assert out.fold_id.ge(0).sum() == 14801
    return out


def position_state(t, bid, ask, trade, row):
    f = row.entry_ns
    times = f + np.arange(0, 901, 10, dtype=np.int64) * NS
    idx = t.searchsorted(times, "right") - 1
    mid = (bid[idx] + ask[idx]) / (2 * NS)
    path = row.side * (mid - mid[0])
    last = path[-31:]
    walk = np.abs(np.diff(last)).sum()
    tt, qty, turnover, delta = trade
    i, j, k = tt.searchsorted([f, f + 600 * NS, f + 900 * NS], "right")
    total = qty[k] - qty[i]
    late_qty = qty[k] - qty[j]
    result = dict(move=path[-1], earlier=path[60], recent=last[-1]-last[0],
                  recent_range=np.ptp(last), efficiency=abs(last[-1]-last[0])/walk if walk else 0.,
                  high=path.max(), low=path.min(), giveback=path.max()-path[-1],
                  above_fraction=(path > 0).mean(), spread=(ask[idx[-1]]-bid[idx[-1]])/NS,
                  entry_spread=(ask[idx[0]]-bid[idx[0]])/NS,
                  contracts=total, recent_contracts=late_qty,
                  effort=late_qty/abs(last[-1]-last[0]) if abs(last[-1]-last[0]) > 1e-8 else np.nan,
                  flow=row.side*(delta[k]-delta[j])/late_qty if late_qty else np.nan,
                  vwap_distance=row.side*(mid[-1]-(turnover[k]-turnover[i])/total) if total else np.nan)
    return result


def market_day(item, catalog, check=False):
    date, entries = item
    low, high = archive.session_hours.session_bounds_ns(date)
    result = []
    for utc, bank in entries.groupby("utc_date"):
        bounds = [("available_ns", ">=", low), ("available_ns", "<", high)]
        table = pq.read_table(Path(catalog[utc][0]["market"]) / "quotes.parquet",
                              columns=archive.QCOL, filters=bounds, use_threads=False)
        src = {k: table[k].to_numpy() for k in archive.QCOL}
        take = np.r_[np.diff(src["available_ns"]) != 0, True]
        src = {k: v[take] for k, v in src.items()}
        trade_tab = pq.read_table(archive.replay.TRADES / "trades" / (utc + ".parquet"),
                                  columns=["ts_recv", "size", "side", "price"],
                                  filters=[("ts_recv", ">=", low), ("ts_recv", "<", high)], use_threads=False)
        tt, volume, side, price = [trade_tab[k].to_numpy() for k in trade_tab.column_names]
        volume = volume.astype(np.int64)
        trade = (tt, np.r_[0, volume.cumsum()], np.r_[0., np.cumsum(volume * (price / NS))],
                 np.r_[0, np.cumsum(volume * np.select([side == 66, side == 65], [1, -1], 0))])
        segments = {src["available_ns"][i]: (i, j) for i, j in archive.runs(src)}
        for start, group in bank.groupby("segment_start"):
            i, j = segments[start]
            t, bid, ask = [src[c][i:j] for c in ("available_ns", "bid_nano", "ask_nano")]
            for row in group.itertuples():
                f = row.entry_ns
                deadline = f + 900 * NS
                sample = dict(origin_id=row.origin_id, alive=False)
                ix = t.searchsorted(f, "right") - 1
                if deadline <= t[-1] and (row.reverse_5 < 0 or row.reverse_5 >= deadline):
                    sample["alive"] = True
                    snapshot = position_state(t, bid, ask, trade, row)
                    if check:
                        cut = t.searchsorted(deadline, "right")
                        c = tt.searchsorted(deadline, "right")
                        tr = (tt[:c], *[v[:c+1] for v in trade[1:]])
                        prefix = position_state(t[:cut], bid[:cut], ask[:cut], tr, row)
                        np.testing.assert_allclose(list(snapshot.values()), list(prefix.values()), equal_nan=True)
                    sample.update(snapshot)
                for minutes in HORIZONS:
                    end = f + minutes * 60 * NS
                    if 0 <= row.reverse_5 < end:
                        end = max(row.reverse_5, f)
                    end += LATENCY
                    valid = end <= t[-1]
                    sample[f"end_{minutes}"] = end if valid else -1
                    sample[f"f_{minutes}"] = sample[f"i_{minutes}"] = np.nan
                    if valid:
                        k = t.searchsorted(end, "right") - 1
                        long = (bid[k] - ask[ix]) / NS
                        short = (bid[ix] - ask[k]) / NS
                        sample[f"f_{minutes}"], sample[f"i_{minutes}"] = (long, short) if row.side > 0 else (short, long)
                assert sample["end_15"] == row.exit_5
                np.testing.assert_allclose([sample["f_15"],sample["i_15"]], [row.follow_5,row.opp_5], equal_nan=True)
                result.append(sample)
    return result


def main():
    origins = slots()
    cat = archive.replay.source_catalog()
    rows = []
    dates = list(origins.groupby("date"))
    blind_dates = {dates[n][0] for n in (1, len(dates)//2, len(dates)-2)}
    with ThreadPoolExecutor(max_workers=2) as workers:
        for day in workers.map(lambda x: market_day(x, cat, x[0] in blind_dates), dates):
            rows.extend(day)
    bank = origins.merge(pd.DataFrame(rows), on="origin_id", validate="one_to_one")
    assert len(bank) == len(origins)
    bank.to_parquet(HERE / "states.parquet", index=False)
    print(dict(slots=len(bank), outer=int(bank.fold_id.ge(0).sum()), alive=int(bank.alive.sum()),
               prefix_checks=int((bank.alive & bank.date.isin(blind_dates)).sum())), flush=True)


if __name__ == "__main__":
    main()
