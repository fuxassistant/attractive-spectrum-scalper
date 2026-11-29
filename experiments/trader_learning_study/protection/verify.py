"""Check saved predictions, chronological account and selected prices on raw native books."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from paths import FEATURES, OUT, RUN, LATENCY, NS, parent


def main():
    d = pd.read_parquet(OUT/"decisions.parquet")
    active = d.decision_ns.ge(0)
    eligible = d[active].copy()
    assert not any(f.startswith(("cash","exit")) for f in FEATURES)
    receipts = pd.read_csv(OUT/"training_receipts.csv",dtype={"last_train_exit_ns":"Int64"}).dropna()
    assert (receipts.last_train_exit_ns < receipts.cut_ns).all()
    bundle = joblib.load(OUT/"last_fold_model.joblib")
    tail = eligible[eligible.fold_id==d.fold_id.max()]
    with threadpool_limits(limits=1):
        np.testing.assert_allclose(bundle["model"].predict(tail[bundle["features"]]),tail.forecast_delta)
    portfolio = pd.read_parquet(OUT/"accounts.parquet")
    for name, ledger in portfolio.groupby("policy"):
        cases = ledger.merge(d[["origin_id","signal_ns"]],on="origin_id",validate="one_to_one")
        reserved = np.where(cases.exit_ns>=0,cases.exit_ns,cases.signal_ns+901*NS)
        assert (cases.signal_ns.to_numpy()[1:]>=reserved[:-1]).all()
    # Review one observation from every available combination of side, unknown and decision class.
    eligible["resolved"] = eligible.cash_protect.notna()
    eligible["changed"] = eligible.exit_base.ne(eligible.exit_protect)
    sample = eligible.groupby(["side_actual","resolved","changed","arm"],group_keys=False).sample(n=1,random_state=101)
    source = pd.read_parquet(RUN.parent/"gc_session_trend_20261124/data/opportunities.parquet",
                             columns=["origin_id","segment_start","utc_date"])
    sample = sample.merge(source,on="origin_id",validate="one_to_one")
    archive = parent.historical.archive
    catalog = archive.replay.source_catalog()
    for (date,utc),g in sample.groupby(["date","utc_date"]):
        lo,hi = archive.session_hours.session_bounds_ns(date)
        tab = pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                            filters=[("available_ns",">=",lo),("available_ns","<",hi)])
        q = {c:tab[c].to_numpy() for c in archive.QCOL}
        distinct = np.r_[np.diff(q["available_ns"])!=0,True]
        q = {c:a[distinct] for c,a in q.items()}
        segments = {q["available_ns"][a]:(a,b) for a,b in archive.runs(q)}
        for p in g.itertuples():
            a,b = segments[p.segment_start]
            t = q["available_ns"][a:b]
            buy = p.side_actual==1
            buybook = q["ask_nano" if buy else "bid_nano"][a:b]
            sellbook = q["bid_nano" if buy else "ask_nano"][a:b]
            i = t.searchsorted(p.entry_ns,side="right")-1
            j = t.searchsorted(p.decision_ns)
            marks = p.side_actual*(sellbook.astype(np.int64)-int(buybook[i]))/NS
            top = np.maximum.accumulate(marks[i:j+1])
            first_pullback = (top>=2) & (np.rint((top-marks[i:j+1])*10)>=5)
            assert np.flatnonzero(first_pullback)[0] == j-i
            np.testing.assert_allclose([marks[j],top[-1],marks[i:j+1].min()],
                                       [p.mark,p.peak_to_date,p.worst_to_date])
            stop = t.searchsorted(p.exit_base-LATENCY,side="right") if p.exit_base>=0 else len(t)
            zero = np.flatnonzero(marks[j:stop]<=0)
            expect = t[j+zero[0]]+LATENCY if len(zero) else p.exit_base
            if expect>t[-1]:
                expect=-1
            assert expect == p.exit_protect
            cash = marks[t.searchsorted(expect,side="right")-1] if expect>=0 else np.nan
            np.testing.assert_allclose(cash,p.cash_protect,equal_nan=True)
    checks = dict(native_raw_independent_cases=len(sample),all_prefix_truncations=int(active.sum()),
                  portfolios_checked=portfolio.policy.nunique(),final_fold_predictions=len(tail),
                  temporal_cutoffs_checked=len(receipts),nonoverlap=True)
    (OUT/"verification.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(checks)


if __name__=="__main__":
    main()
