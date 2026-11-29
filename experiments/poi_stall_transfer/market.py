"""Build September GCZ6 BBO, print-based VWAP and time-stamped POI maps using only native inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from experiments.poi_atlas.later import inventory
from experiments.poi_persistence.transfer import INSTRUMENT, PUBLISHER, rebuild
from experiments.poi_route_risk.prepare import CACHE, NS, build_clocks, clock, trade_windows
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from spectrum.market.calendar import MarketCalendar


OUT = Path("research_results/poi_stall_transfer")
MAP = OUT / "map"
SPOT_FILE = Path("data/raw/ctrader/OHLC/xauusd_m1_full.csv")


def completed_spot_minutes():
    # Only an auxiliary support field. Never read OHLC values or use the currently forming minute.
    minutes = []
    for chunk in pd.read_csv(SPOT_FILE, usecols=["timestamp_ms"], chunksize=800000):
        value = chunk.timestamp_ms.to_numpy(dtype=np.int64)
        keep = value >= pd.Timestamp("2026-08-31", tz="UTC").value // 1000000
        minutes.append(value[keep] // 60000)
    result = np.concatenate(minutes)
    assert np.all(np.diff(result) > 0)
    return result


def tape(raw, path, expected_digest, route):
    source = GlbxZipMboSource(path, raw)
    chunks = []
    for block in source:
        tr = block[(block["action"] == b"T") & (block["publisher_id"] == PUBLISHER)
                   & (block["instrument_id"] == INSTRUMENT) & (block["channel_id"] == route[2])]
        if len(tr):
            chunks.append(pd.DataFrame({"ts_recv": tr["ts_recv"].astype("int64"),
                                        "price": tr["price"].astype("float64") / NS,
                                        "size": tr["size"].astype("int64")}))
    if source.compressed_sha256 != expected_digest:
        raise ValueError("Trade and book source digests differ")
    return pd.concat(chunks, ignore_index=True)


def quotes_frame(q):
    times = q[:, 0]
    start = np.r_[0, np.flatnonzero(np.diff(times)) + 1]
    end = np.r_[start[1:] - 1, len(times) - 1]
    t, bid, ask, bq, aq, epoch = q[end].T
    valid = np.logical_and.reduceat((q[:, 1] > 0) & (q[:, 2] > q[:, 1]) &
                                    (q[:, 3] > 0) & (q[:, 4] > 0), start) & (epoch == q[start, 5])
    breaks = np.r_[True, (np.diff(t) > 15*NS) | (epoch[1:] != epoch[:-1]) | ~valid[1:] | ~valid[:-1]]
    seg = np.where(valid, breaks.cumsum(dtype="int32"), -1)
    return pd.DataFrame(dict(available_ns=t, bid_nano=bid, ask_nano=ask, bid_size=bq, ask_size=aq,
                             valid=valid, epoch=epoch.astype("int32"), seg=seg.astype("int32")))


def map_day(day, native, trades, spot):
    t = native.available_ns.to_numpy()
    b, a, seg = (native[k].to_numpy() for k in ["bid_nano", "ask_nano", "seg"])
    bell = clock(day, "17:00", "America/New_York")
    london = clock(day, "08:00", "Europe/London")
    grid = np.arange(clock(day, "00:00", "UTC"), bell + NS, NS, dtype=np.int64)
    ix = np.maximum(t.searchsorted(grid, "right") - 1, 0)
    good = (t[ix] <= grid) & (grid - t[ix] <= 15*NS) & (seg[ix] >= 0)
    recent = good & (grid - t[ix] <= NS)
    native_entry = recent & (grid >= london) & (grid < bell) & ~MarketCalendar().closed(grid)
    previous_minute = grid // (60*NS) - 1
    spot_ok = np.isin(previous_minute, spot)
    s = pd.DataFrame(dict(t=grid, seg=np.where(good, seg[ix], -1), bid=np.where(good, b[ix]/NS, np.nan),
                          ask=np.where(good, a[ix]/NS, np.nan), entry=native_entry, entry_native=native_entry,
                          entry_spot=native_entry & spot_ok, previous_spot_minute_seen=spot_ok,
                          bbo_asof_ns=np.where(good, t[ix], -1)))
    for key,values in trade_windows(trades.ts_recv.to_numpy(), trades.price.to_numpy(),
                                    trades["size"].to_numpy(), grid, london).items():
        s[key] = values
    end = t.searchsorted(bell, "right")
    bricks,zones = build_clocks(t[:end], b[:end], a[:end], seg[:end])
    return s,bricks,zones


def run(job):
    day, path, spot = job
    folder = MAP/day
    if (folder/"market_receipt.json").exists():
        return day
    folder.mkdir(exist_ok=True, parents=True)
    q, receipt = rebuild(path, day)
    native = quotes_frame(q)
    del q
    trades = tape(receipt["member"], path, receipt["sha256"], receipt["route"])
    s, bricks, zones = map_day(day, native, trades, spot)
    for name, frame in [("quotes", native), ("seconds", s), ("bricks", bricks), ("zones", zones), ("trades", trades)]:
        frame.to_parquet(folder/(name+".parquet"), index=False, compression="zstd", row_group_size=131072)
    receipt.update(archive=str(path), known_seconds=int(s.seg.ge(0).sum()), primary_admission_seconds=int(s.entry.sum()),
                   previous_spot_minute_admission_seconds=int(s.entry_spot.sum()), print_count=len(trades),
                   native_unique_times=len(native), segments_gap_s=15, slot_quote_max_age_s=1,
                   groups_through_first_stop_known_only=False)
    # A receipt is published only once all inputs are durable.
    (folder/"market_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(day, "ready", len(native), "book updates", len(trades), "trades", flush=True)
    return day


def main(workers):
    MAP.mkdir(parents=True, exist_ok=True)
    jobs = inventory()
    available = {d for d,_ in jobs} | {"2026-09-01"}
    history = MAP/"2026-09-01"
    history.mkdir(exist_ok=True)
    for name in ("seconds","bricks","zones"):
        shutil.copyfile(CACHE/history.name/(name+".parquet"), history/(name+".parquet"))
    sources = []
    for day,archive in jobs:
        previous = str(np.busday_offset(day, -1))
        sources.append(dict(date=day, key=day, symbol="GCZ6", previous=previous if previous in available else None,
                            archive=str(archive), source_exposure="earlier post-stop experiment on quarterly-hour anchors"))
    (OUT/"sources.json").write_text(json.dumps(sources,indent=2),encoding="utf8")
    spot=completed_spot_minutes()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run, [(d,p,spot) for d,p in jobs]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    main(parser.parse_args().workers)
