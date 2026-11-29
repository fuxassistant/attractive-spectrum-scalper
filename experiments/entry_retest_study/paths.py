"""Native first-return-to-entry decisions after the archived positive pullback."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.trader_learning_study.protection.paths import (
    FEATURES as EARLY_FEATURES, LATENCY, NS, decision as pullback, parent,
)

SOURCE = ROOT / "research_results"
OUT = SOURCE / "entry_retest_study"
OLD = SOURCE / "trader_learning_study/protection/paths.parquet"
ORIGINS = SOURCE / "gc_session_trend_20261124/data/opportunities.parquet"
LEDGER = SOURCE / "gc_weekly_sequence_20261124/evaluation/ledger.parquet"
RETEST_FEATURES = [
    "retest_seconds", "rt_mark", "rt_spread", "rt_peak", "rt_progress_fraction",
    "rt_path", "rt_recoveries", "rt_change_5s", "rt_trade_volume", "rt_trade_flow",
    "rt_quote_imbalance",
]


def native_columns(path, names, time, low, high):
    table = pq.read_table(path, columns=names, filters=[(time, ">=", low), (time, "<", high)],
                          use_threads=False)
    data = {name: table[name].to_numpy() for name in names}
    assert (np.diff(data[time]) >= 0).all()
    return data


def capture(catalog, utc, day):
    archive = parent.historical.archive
    low, high = archive.session_hours.session_bounds_ns(day)
    market, trades = catalog[utc]
    assert market["entry"]["selection"]["symbol"] == trades["symbol"]
    assert market["key"] == trades["capture"]
    quotes = native_columns(Path(market["market"])/"quotes.parquet",
                            [*archive.QCOL, "bid_size", "ask_size"], "available_ns", low, high)
    last = np.r_[np.diff(quotes["available_ns"]) != 0, True]
    quotes = {name: v[last] for name, v in quotes.items()}
    prints = native_columns(archive.replay.TRADES/"trades"/(utc+".parquet"),
                            ["ts_recv", "size", "side"], "ts_recv", low, high)
    return quotes, prints, market, trades


def retest(q, prints, row, end):
    """All book observations at decision publication, all trades strictly earlier."""
    t = q["available_ns"]
    i = t.searchsorted(row.entry_ns, side="right") - 1
    j = t.searchsorted(row.decision_ns)
    last = t.searchsorted(end, side="left")
    side = row.side_actual
    entry = q["ask_nano" if side == 1 else "bid_nano"][i]
    book = q["bid_nano" if side == 1 else "ask_nano"]
    diff = side * (book[j:last].astype(np.int64) - int(entry))
    assert len(diff) and t[j] == row.decision_ns and diff[0] > 0
    hits = np.flatnonzero(diff <= 0)
    if not len(hits):
        return None
    h = int(hits[0])
    k = j+h
    at = int(t[k])
    horizon = at-row.decision_ns
    assert horizon > 0 and np.isclose(diff[0] / NS, row.mark)
    path = diff[:h+1]
    # Number of completed recrossings of the pullback mark from below.
    restored = (path[1:] >= path[0]) & (path[:-1] < path[0])
    duration = np.diff(t[j:k+1])
    path_length = np.abs(np.diff(path)).sum()/NS
    assert path_length > 0  # the positive pullback mark has since crossed zero
    prior_peak = round(row.peak_to_date * NS)
    earlier = max(j, t[:k+1].searchsorted(at-5*NS, side="right")-1)
    tt = prints["ts_recv"]
    first = tt.searchsorted(row.decision_ns, side="right")
    stop = tt.searchsorted(at, side="left")
    qty = prints["size"][first:stop].astype(np.int64)
    aggressor = prints["side"][first:stop]
    volume = int(qty.sum())
    signed = int(qty[aggressor==66].sum()) - int(qty[aggressor==65].sum())
    bid_size, ask_size = int(q["bid_size"][k]), int(q["ask_size"][k])
    assert bid_size + ask_size > 0
    return dict(
        retest_ns=at, retest_seconds=horizon/NS, rt_mark=path[-1]/NS,
        rt_spread=(int(q["ask_nano"][k])-int(q["bid_nano"][k]))/NS,
        rt_peak=path.max()/NS, rt_progress_fraction=float(duration[path[:-1]>prior_peak].sum())/horizon,
        rt_path=path_length, rt_recoveries=int(restored.sum()),
        rt_change_5s=side*(int(book[k])-int(book[earlier]))/NS,
        rt_trade_volume=volume, rt_trade_flow=side*signed/volume if volume else 0.,
        rt_volume_per_dollar=volume/path_length,
        rt_quote_imbalance=side*(bid_size-ask_size)/(bid_size+ask_size),
    )


def native_row(row, q, prints):
    t = q["available_ns"]
    assert row.support_end_ns == t[-1] and t[0] <= row.signal_ns
    deadline = row.entry_ns + 900*NS
    # Published exit condition wins timestamp ties. An absent reversal uses the
    # original timer; unknown execution beyond continuous support stays unknown.
    end = max(row.entry_ns, row.flip_ns) if 0 <= row.flip_ns < deadline else deadline
    base_clock = end+LATENCY if end+LATENCY <= t[-1] else -1
    assert base_clock == row.exit_base
    i = t.searchsorted(row.entry_ns, side="right")-1
    paid = int(q["ask_nano" if row.side_actual==1 else "bid_nano"][i])
    sellable = q["bid_nano" if row.side_actual==1 else "ask_nano"]
    if base_clock >= 0:
        k = t.searchsorted(base_clock,side="right")-1
        np.testing.assert_allclose(row.cash_base,row.side_actual*(int(sellable[k])-paid)/NS)
    result = dict(origin_id=row.origin_id, entry_price=paid/NS if row.entry_ns<=t[-1] else np.nan,
                  retest_ns=-1, exit_close=row.exit_base, cash_close=row.cash_base,
                  status="no_pullback" if base_clock>=0 else "support_before_pullback_or_exit")
    early = pullback(t, q["bid_nano"], q["ask_nano"], row.entry_ns, end, row.side_actual)
    if early is None:
        assert row.decision_ns < 0
        return result
    for name,value in early.items():
        if name=="decision_ns":
            assert value == row.decision_ns
        else:
            np.testing.assert_allclose(value, getattr(row,name), rtol=0, atol=1e-12)
    fresh = retest(q, prints, row, end)
    if fresh is None:
        result["status"] = "no_retest" if base_clock>=0 else "support_before_retest_or_exit"
        return result
    at = fresh["retest_ns"]
    cut = t.searchsorted(at, side="right")
    cut_print = prints["ts_recv"].searchsorted(at, side="left")
    q_prefix = {k: v[:cut] for k,v in q.items()}
    tr_prefix = {k: v[:cut_print] for k,v in prints.items()}
    assert retest(q_prefix, tr_prefix, row, at+1) == fresh
    assert np.all(sellable[i:cut] > 0)
    assert row.entry_ns <= row.decision_ns < at < end
    close = at+LATENCY
    result.update(fresh)
    if close > t[-1]:
        result.update(exit_close=-1, cash_close=np.nan, status="fill_unknown")
    else:
        k = t.searchsorted(close, side="right") - 1
        qty = q["bid_size" if row.side_actual==1 else "ask_size"][k]
        assert t[k] <= close and qty >= 1
        cash = row.side_actual*(int(sellable[k])-paid)/NS
        result.update(exit_close=close, cash_close=cash,
                      status="paired" if base_clock>=0 else "hold_unknown")
    # A prior prearmed local stop crosses precisely here, evaluated independently.
    assert result["exit_close"] == row.exit_protect
    np.testing.assert_allclose(result["cash_close"], row.cash_protect, equal_nan=True)
    return result


def day_block(item, catalog):
    day, group = item
    records, receipts = [], []
    for utc,batch in group.groupby("utc_date"):
        quotes, prints, market, trades = capture(catalog, utc, day)
        assert set(batch.symbol) == {trades["symbol"]}
        runs = {quotes["available_ns"][a]:(a,b) for a,b in parent.historical.archive.runs(quotes)}
        for start, rows in batch.groupby("segment_start"):
            a,b = runs[start]
            q = {k:v[a:b] for k,v in quotes.items()}
            records.extend(native_row(row,q,prints) for row in rows.itertuples())
        receipts.append(dict(utc_date=utc,contract=trades["symbol"],capture=market["key"],
                             quote_sha256=market["market_payloads"]["quotes.parquet"],
                             trade_sha256=trades["file"]["sha256"]))
    return records, receipts


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"features.json").write_text(json.dumps(dict(EARLY_FEATURES=EARLY_FEATURES,
                        RETEST_FEATURES=RETEST_FEATURES, DIAGNOSTICS=["rt_volume_per_dollar"]),indent=2))
    d = pd.read_parquet(OLD)
    origin = pd.read_parquet(ORIGINS, columns=["origin_id","utc_date","segment_start","symbol"])
    clock = pd.read_parquet(LEDGER, columns=["origin_id","support_end_ns","flip_ns"])
    d = d.merge(origin,on="origin_id",validate="one_to_one").merge(clock,on="origin_id",validate="one_to_one")
    assert len(d)==2500 and d.signal_ns.is_monotonic_increasing
    catalog = parent.historical.archive.replay.source_catalog()
    records, receipts = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(rows, files) in enumerate(pool.map(lambda v: day_block(v,catalog), d.groupby("date"))):
            records.extend(rows)
            receipts.extend(files)
            if i%50==0:
                print("processed session",i+1,"rows",len(records),flush=True)
    d = d.merge(pd.DataFrame(records),on="origin_id",validate="one_to_one")
    eligible = d.retest_ns.ge(0)
    assert d[RETEST_FEATURES].notna().all(axis=1).equals(eligible)
    assert d.loc[~eligible,RETEST_FEATURES].isna().all().all()
    assert (d.loc[eligible,"decision_ns"]<d.loc[eligible,"retest_ns"]).all()
    assert np.allclose(d.cash_close, d.cash_protect, equal_nan=True)
    assert np.array_equal(d.exit_close,d.exit_protect)
    target = OUT/"paths.parquet"
    tmp = OUT/"paths.build.parquet"
    d.to_parquet(tmp,index=False)
    tmp.replace(target)
    pd.DataFrame(receipts).drop_duplicates().to_csv(OUT/"path_sources.csv",index=False)
    receipt=dict(origins=len(d),sessions=d.date.nunique(),pullbacks=int(d.decision_ns.ge(0).sum()),
                 physical_prefix_checks=int(eligible.sum()),native_close_matches_prior=True,
                 paired=int((eligible & d.cash_base.notna() & d.cash_close.notna()).sum()),
                 states={k:int(v) for k,v in d.status.value_counts().items()},
                 sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in [OLD,ORIGINS,LEDGER]},
                 output_sha256=sha256(target.read_bytes()).hexdigest())
    (OUT/"path_receipt.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__":
    main()
