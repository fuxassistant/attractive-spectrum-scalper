"""Build decision prefixes and executable protection alternatives on the original GC book."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "research_results/gc_weekly_sequence_20261124"
OUT = ROOT / "research_results/trader_learning_study/protection"
sys.path.insert(0, str(RUN / "protection"))
import native_actions as parent
import session_rule

NS = 10**9
LATENCY = NS // 10
FEATURES = ["side_actual", "scale", "entry_confidence", "mark", "peak_to_date",
            "worst_to_date", "position_seconds", "seconds_from_peak", "spread", "change_5s"]


def decision(t, bid, ask, entry, stop, side):
    """First drawdown after +2. Only quote timestamps strictly before a pending exit count."""
    k = t.searchsorted(entry, side="right") - 1
    end = t.searchsorted(stop, side="left")
    if end <= k or k < 0:
        return None
    paid = (ask if side == 1 else bid)[k]
    book = bid if side == 1 else ask
    mark = side * (book[k:end].astype(np.int64) - paid)
    peak = np.maximum.accumulate(mark)
    hits = np.flatnonzero((peak >= 2 * NS) & (peak - mark >= NS // 2))
    if not len(hits):
        return None
    j = int(hits[0])
    if mark[j] <= 0:
        return None
    clock = t[k+j]
    last_peak = np.flatnonzero(mark[:j+1] == peak[j])[-1]
    lag = max(k, t.searchsorted(clock - 5 * NS, side="right") - 1)
    return dict(decision_ns=int(clock), mark=mark[j]/NS, peak_to_date=peak[j]/NS,
                worst_to_date=mark[:j+1].min()/NS, position_seconds=(clock-entry)/NS,
                seconds_from_peak=(clock-t[k+last_peak])/NS, spread=(ask[k+j]-bid[k+j])/NS,
                change_5s=side*(int(book[k+j])-int(book[lag]))/NS)


def day_block(item, catalog):
    date, group = item
    archive = parent.historical.archive
    lo, hi = archive.session_hours.session_bounds_ns(date)
    out = []
    for utc, batch in group.groupby("utc_date"):
        path = Path(catalog[utc][0]["market"]) / "quotes.parquet"
        tab = pq.read_table(path, columns=archive.QCOL,
                            filters=[("available_ns", ">=", lo), ("available_ns", "<", hi)],
                            use_threads=False)
        cols = {c: tab[c].to_numpy() for c in archive.QCOL}
        keep = np.r_[np.diff(cols["available_ns"]) != 0, True]
        cols = {c: x[keep] for c, x in cols.items()}
        runs = {cols["available_ns"][a]: (a,b) for a,b in archive.runs(cols)}
        for start, cases in batch.groupby("segment_start"):
            a,b = runs[start]
            t, bid, ask = (cols[c][a:b] for c in ("available_ns", "bid_nano", "ask_nano"))
            for p in cases.itertuples():
                end = p.exit_base - LATENCY if p.exit_base >= 0 else min(t[-1]+1, p.signal_ns+900*NS)
                features = decision(t, bid, ask, p.entry_ns, end, p.side_actual)
                record = dict(origin_id=p.origin_id, decision_ns=-1,
                              exit_protect=p.exit_base, cash_protect=p.cash_base)
                if features is not None:
                    record.update(features)
                    # Until this first strictly positive retrace no zero crossing after +2 was possible.
                    # Therefore the legacy lock2 payoff is exactly our protect arm on eligible prefixes.
                    if p.exit_lock2 >= 0:
                        assert p.exit_lock2 > features["decision_ns"]
                    record.update(exit_protect=p.exit_lock2, cash_protect=p.cash_lock2)
                    cut = t.searchsorted(features["decision_ns"], side="right")
                    truncated = decision(t[:cut], bid[:cut], ask[:cut], p.entry_ns,
                                         features["decision_ns"]+1, p.side_actual)
                    assert features == truncated
                out.append(record)
    return out


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    # allocate writes its historical-calibration receipt; direct it to this study.
    session_rule.HERE = OUT
    d = session_rule.allocate(session_rule.data())
    native = pd.read_parquet(RUN / "protection/native_actions.parquet",
                             columns=["origin_id","exit_base","cash_base","exit_lock2","cash_lock2"])
    starts = pd.read_parquet(RUN.parent / "gc_session_trend_20261124/data/opportunities.parquet",
                             columns=["origin_id","segment_start"])
    d = d.merge(native,on="origin_id", validate="one_to_one").merge(starts,on="origin_id", validate="one_to_one")
    d["side_actual"] = d.side * d.act
    d["entry_confidence"] = (d.p_follow - .5).abs()
    catalog = parent.historical.archive.replay.source_catalog()
    out = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for records in pool.map(lambda x: day_block(x,catalog), d.groupby("date")):
            out.extend(records)
    inputs = ["origin_id","date","fold_id","session_bucket","signal_ns","entry_ns","side_actual",
              "scale","entry_confidence","context_threshold","exit_base","cash_base","exit_lock2","cash_lock2"]
    d = d[inputs].merge(pd.DataFrame(out), on="origin_id", validate="one_to_one")
    assert len(d)==2500 and d.signal_ns.is_monotonic_increasing
    active = d.decision_ns.ge(0)
    assert d.loc[active,FEATURES].notna().all().all()
    assert (d.loc[active,"entry_ns"] <= d.loc[active,"decision_ns"]).all()
    d.to_parquet(OUT / "paths.parquet",index=False)
    print({"proposals":len(d),"truncated_prefix_checks":int(active.sum())},flush=True)

if __name__ == "__main__":
    main()
