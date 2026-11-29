"""Recreate decision features, independent order costs, label cutoffs and replay controls."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.small_take_player.inputs import book
from experiments.landmark_level_routes.paths import LAT, NS
from .dataset import OUT
from .macro_forecast import METRICS
from .poi_quote_risk_data import record
from .poi_quote_risk_fit import FLOOR, PRE, TARGETS, predictions


def raw_marks(arrays, stamps):
    t, bid, ask, epoch, valid, bs, az = arrays
    i = t.searchsorted(stamps, "right") - 1
    assert min(i) >= 0 and max(stamps) <= t[-1]
    assert np.all(stamps - t[i] <= 15*NS) and np.all(valid[i])
    assert np.all(epoch[i] == epoch[i[0]]) and np.all((bs[i]>0)&(az[i]>0)&(bid[i]<ask[i]))
    return bid[i] / NS, ask[i] / NS


def native(data):
    dates = np.random.default_rng(17283).choice(sorted(data.day.unique()), size=8, replace=False)
    count = 0
    prefixes = 0
    for day in sorted(dates):
        raw = book(day)
        fields = ["available_ns", "bid_nano", "ask_nano", "epoch", "valid", "bid_size", "ask_size"]
        arrays = tuple(raw[v].to_numpy() for v in fields)
        compressed = tape(day)
        g = data[data.day.eq(day) & data.prefix_ok & data.suffix_ok]
        for _, stage in g.groupby("stage"):
            subset = stage.sample(min(3,len(stage)),random_state=2391)
            for r in subset.itertuples():
                signal = int(r.signal)
                for prefix in [True,False]:
                    start = signal - 11*NS if prefix else signal
                    b, a = raw_marks(arrays, start + np.arange(101, dtype=np.int64)*LAT)
                    mid = (b+a)/2
                    metrics = [np.ptp(mid), max(a-b), np.median(a-b),
                        max(0., max(b[:-1]-b[1:]), max(a[1:]-a[:-1])),
                        max(max(a[:-1]-b[1:]), max(a[1:]-b[:-1]))]
                    names = [("pre_" if prefix else "post_")+c for c in METRICS]
                    np.testing.assert_allclose(metrics, [getattr(r,q) for q in names], atol=1.e-7)
                b, a = raw_marks(arrays, signal + np.arange(3, dtype=np.int64)*LAT)
                paid = a[1]-b[2] if r.side>0 else a[2]-b[1]
                np.testing.assert_allclose([a[0]-b[0],a[1]-b[1],paid],
                    [r.spread_now,r.fill_spread,r.actual_roundtrip], atol=1.e-7)
                count += 1
                rawt, stamps, bids, asks, seg = compressed
                j = stamps.searchsorted(signal,"right")
                raw_j = rawt.searchsorted(signal,"right")
                # At a real decision a watermark exists even when no message changes bid or ask at T.
                short = (np.r_[rawt[:raw_j],signal], np.r_[stamps[:j],signal],
                         np.r_[bids[:j],bids[j-1]], np.r_[asks[:j],asks[j-1]], np.r_[seg[:j],seg[j-1]])
                reduced = record(short, signal, int(r.side))
                assert reduced["prefix_ok"] and not reduced["suffix_ok"] and np.isnan(reduced["actual_roundtrip"])
                for q in [*PRE,"spread_now","reversals","spread_changes","gross","efficiency"]:
                    np.testing.assert_allclose(reduced[q],getattr(r,q),atol=1.e-7)
                prefixes += 1
    return dict(native_dates=sorted(str(d) for d in dates), raw_complete_windows=count*2,
                raw_100ms_order_pairs=count, physically_removed_after_signal=prefixes)


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    data = pd.read_parquet(OUT / "poi_quote_risk_data.parquet")
    saved = pd.read_parquet(OUT / "poi_quote_risk_predictions.parquet")
    clocks = pd.read_parquet(OUT / "macro_prediction_inputs.parquet")
    report = native(data)
    total = 0
    for stage, f in data.groupby("stage"):
        suspicious = f.copy()
        for target in TARGETS:
            suspicious.loc[suspicious.day.ge(FLOOR) & suspicious[target].notna(),target] = 1234567.
        new,_ = predictions(suspicious,clocks)
        original = saved[saved.stage.eq(stage)]
        firstweek = pd.to_datetime(original.loc[original.day.ge(FLOOR),"day"]).min().to_period("W-SUN")
        key=["id","stage","target","model","cadence"]
        allowed=(original.cadence.eq("frozen") | (pd.to_datetime(original.day).dt.to_period("W-SUN")==firstweek))
        left=original[allowed].set_index(key).sort_index()
        right=new.set_index(key).loc[left.index]
        for col in ["p","boundary","gate","constant"]:
            np.testing.assert_allclose(left[col],right[col],rtol=1.e-9,equal_nan=True)
        total += len(left)
    folds = pd.read_csv(OUT / "poi_quote_risk_folds.csv")
    assert (folds.last_label_ns < folds.first_test_ns).all()
    days = pd.read_parquet(OUT / "poi_quote_risk_account_days.parquet")
    null = days[days.arm.str.startswith("null_")]
    chosen=days[days.arm.eq("risk_veto")].set_index(["system","day"])
    for col in ["veto","candidates"]:
        np.testing.assert_equal(null[col].to_numpy(),chosen.loc[pd.MultiIndex.from_frame(null[["system","day"]]),col].to_numpy())
    report.update(forecasts_reproduced_with_future_labels_poisoned=total,causal_fold_cutoffs=len(folds),
                  null_daily_veto_counts_verified=len(null),independently_verified_max_time_ns=10*NS)
    (OUT / "poi_quote_risk_verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
