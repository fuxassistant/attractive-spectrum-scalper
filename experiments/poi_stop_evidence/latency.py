"""Reprice a single post-stop leg at fixed initial fills and fixed public signals."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_persistence.evaluate import LATERAL, OUT as PLAYER
from experiments.poi_persistence.replay import Book, retry
from experiments.poi_range_ssl.data import OUT as RANGE
from experiments.poi_range_ssl.execution import GAME
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT
from .features import OUT, RAW


RULES = ("signal_same_1","signal_flip_1")


def replay_day(rows, base, source):
    """Read the union of original supported quote windows; release arrays at day return."""
    filters = [[("available_ns",">=",int(r.fill_ns)),("available_ns","<=",int(r.end))]
               for r in rows.itertuples()]
    quote_path = ROOT/"market"/source["key"]/"quotes.parquet"
    raw = pq.read_table(quote_path,columns=RAW+["bid_size","ask_size"],filters=filters,
                        use_threads=False)
    t,b,a,valid,epoch,bs,as_ = (raw[c].to_numpy() for c in RAW+["bid_size","ask_size"])
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Non-monotone native book")
    starts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    last = np.r_[starts[1:]-1,len(t)-1]
    valid = np.logical_and.reduceat(valid & (b>0) & (a>b),starts)
    valid &= np.minimum.reduceat(epoch,starts) == np.maximum.reduceat(epoch,starts)
    t,b,a,epoch,bs,as_ = t[last],b[last]/NS,a[last]/NS,epoch[last],bs[last],as_[last]
    del raw
    records = []
    for r in rows.itertuples():
        lo = t.searchsorted(r.fill_ns)
        hi = t.searchsorted(r.end,side="right")
        cut = slice(lo,hi)
        assert lo < hi and t[lo] == r.fill_ns and t[hi-1] <= r.end
        assert valid[cut].all() and (epoch[cut] == epoch[lo]).all()
        assert (np.diff(t[cut]) <= 15*NS).all()
        book = Book(*(col[cut] for col in (t,b,a,bs,as_)))
        origin = base[r.episode_id]
        assert book.t.searchsorted(origin["initial_end_ns"]) < len(book.t)
        assert origin["initial_end_ns"] < r.decision_ns < r.visit_ns+GAME
        for delay_ms in (100,250):
            for rule in RULES:
                rec = dict(origin,rule=rule,signal=r.signal,decision_ns=r.decision_ns,
                           exit_ns=r.decision_ns,continuation_ms=delay_ms)
                side = r.side if rule == "signal_same_1" else -r.side
                result = retry(rec,book,side,1,r.decision_ns,r.visit_ns+GAME,delay_ms*1_000_000)
                records.append(result)
    return records


def verify_native_fills(paths, sources):
    """Directly verify price/size side from raw rows at every observed 250 ms leg fill."""
    stressed = paths[paths.continuation_ms.eq(250)]
    receipts = []
    for date, rows in stressed.groupby("date"):
        entries = rows.loc[rows.entry_px.notna(),["entry_ns","action_side","entry_px","visible_entry_qty"]].copy()
        exits = rows.loc[rows.exit_px.notna(),["action_exit_ns","action_side","exit_px","visible_exit_qty"]].copy()
        entries.columns = exits.columns = ["available_ns","side","px","qty"]
        exits["side"] *= -1
        all_fills = pd.concat([entries,exits],ignore_index=True)
        if all_fills.empty:
            continue
        native = pd.read_parquet(ROOT/"market"/sources[date]["key"]/"quotes.parquet",
                    columns=["available_ns","bid_nano","ask_nano","bid_size","ask_size","valid"],
                    filters=[("available_ns","in",all_fills.available_ns.unique().tolist())])
        assert native.valid.all()
        joined = all_fills.merge(native.drop_duplicates("available_ns",keep="last"),
                                 on="available_ns",how="left",validate="many_to_one")
        buy = joined.side.eq(1)
        px = np.where(buy,joined.ask_nano,joined.bid_nano)/NS
        size = np.where(buy,joined.ask_size,joined.bid_size)
        np.testing.assert_array_equal(px,joined.px)
        np.testing.assert_array_equal(size,joined.qty)
        receipts.append(dict(date=date,entries=len(entries),exits=len(exits)))
    return pd.DataFrame(receipts)


def main():
    archive = pd.read_parquet(PLAYER/"paths.parquet",filters=[
        ("latency_ms","==",100),("date",">=","2026-06-01"),("date","<=","2026-09-01"),
        ("rule","in",["one_shot",*RULES])])
    legacy = archive[archive.rule.isin(RULES) & archive.signal.isin(LATERAL)].copy()
    signals = legacy.loc[legacy.rule.eq(RULES[0]),
                         ["episode_id","date","fill_ns","side","decision_ns","signal","visit_ns"]]
    fills = pd.read_parquet(RANGE/"fills.parquet",filters=[("latency_ms","==",100)],
                            columns=["episode_id","support_end_ns"])
    signals = signals.merge(fills,on="episode_id",validate="one_to_one")
    signals["end"] = np.minimum(signals.support_end_ns,signals.visit_ns+GAME+NS)
    assert len(signals) * 2 == len(legacy) and signals.date.nunique() == 65 and len(signals) == 685
    base = archive[archive.rule.eq("one_shot")].set_index("episode_id",drop=False).to_dict("index")
    sources = {s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    records = []
    for day,rows in signals.groupby("date",sort=True):
        records.extend(replay_day(rows,base,sources[day]))
    paths = pd.DataFrame(records)[[*legacy.columns,"continuation_ms"]]
    assert not paths.duplicated(["episode_id","rule","continuation_ms"]).any()
    keys = ["episode_id","rule"]
    rebuilt = paths.loc[paths.continuation_ms.eq(100),legacy.columns]
    pd.testing.assert_frame_equal(rebuilt.sort_values(keys).reset_index(drop=True),
                                  legacy.sort_values(keys).reset_index(drop=True),check_exact=True)
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"latency_paths.parquet"
    temp = path.with_suffix(".partial")
    paths.to_parquet(temp,index=False)
    temp.replace(path)
    counts = paths.groupby(["continuation_ms","rule","reason"]).size().rename("n")
    counts.to_csv(OUT/"latency_execution_counts.csv")
    receipts = verify_native_fills(paths,sources)
    receipts.to_csv(OUT/"latency_fill_checks.csv",index=False)
    audit = dict(n_signals=len(signals),dates=signals.date.nunique(),records=len(paths),
                 legacy_paths_exact=len(rebuilt),legacy_columns_exact=list(legacy.columns),
                 stress_native_entries=int(receipts.entries.sum()),stress_native_exits=int(receipts.exits.sum()),
                 original_latency_ms=100,continuation_ms=[100,250],max_game_s=GAME/NS,
                 cost="Displayed native bid/ask and size, zero additional commission; one GC contract.",
                 clocks="Initial entry, stop fill, decision, and 5-minute game deadline fixed. "
                        "Outgoing entry, bracket activation and market exit use continuation_ms.")
    (OUT/"latency_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print("Verified",len(rebuilt),"archived legs over",signals.date.nunique(),"dates.")
    print(counts.to_string())


if __name__ == "__main__":
    main()
