"""Frozen one-lot decision at the first established stall around the first target."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.poi_selfcrit_90.visits import common_state, runs


NS = 10**9
HORIZON = 90 * 60 * NS
CUTOFF = pd.Timestamp("2026-09-02", tz="UTC").value
INPUT = Path("research_results/poi_selfcrit_90")
OUT = Path("research_results/poi_stall_transfer/model")
FEATURES = ("x_risk", "x_dist_return", "x_side", "x_spread", "lag_min", "age_sec",
            "active_at_origin", "x_range300", "x_move60", "x_eff300", "x_near60")


def first_stall(seconds, *, tp_ns, side, target_zone, risk, deadline_ns=None):
    """Return the first confirmed prefix and its features, subject to upstream protection.

    The seconds table starts with the day's available history. Gaps after the
    take invalidate subsequent monitoring. A caller invoking this online can
    supply just the observed prefix; all returned values are prefix-invariant.
    """
    if side not in (-1, 1) or not np.isfinite([risk, target_zone]).all() or risk <= 0:
        raise ValueError("positive risk, finite target and signed side required")
    t = seconds.t.to_numpy(dtype=np.int64)
    origin = int(t.searchsorted(tp_ns, side="right") - 1)
    if origin < 0 or t[origin] != tp_ns // NS * NS:
        return None
    deadline = tp_ns + HORIZON if deadline_ns is None else min(tp_ns + HORIZON, deadline_ns)
    if tp_ns >= deadline:
        return None
    right = int(t.searchsorted(deadline))  # a timer at the same instant takes precedence
    seg = seconds.seg.to_numpy()[:right]
    valid_quote = (np.isfinite(seconds.bid.to_numpy()[:right])
                   & np.isfinite(seconds.ask.to_numpy()[:right]) & (seg == seg[origin]))
    if seg[origin] < 0 or not valid_quote[origin]:
        return None
    continuous = (np.diff(t[:right]) == NS) & valid_quote[:-1] & valid_quote[1:]
    before = np.flatnonzero(~continuous[:origin])
    after = np.flatnonzero(~continuous[origin:])
    left = int(before[-1]+1) if len(before) else 0
    if len(after):
        right = origin + int(after[0]) + 1
    if right-left < 329:
        return None
    bid = seconds.bid.to_numpy()[left:right]
    ask = seconds.ask.to_numpy()[left:right]
    mid = (bid+ask)/2
    valid, compressed = common_state(mid, seg[left:right])
    near = np.r_[0, np.cumsum(np.abs(mid-target_zone) <= 1., dtype=np.int64)]
    dwelling = np.r_[np.zeros(59, bool), near[60:]-near[:-60] >= 30]
    periods = runs(np.where(valid, (dwelling & compressed).astype("int8"), -1))
    i0 = origin-left
    candidates = periods[periods[:, 1] > i0]
    if not len(candidates):
        return None
    start = int(candidates[0, 0])
    i = max(i0, start)
    decision = int(tp_ns) if i == i0 else int(t[left+i])
    w300 = mid[i-299:i+1]
    w60 = w300[-60:]
    path = np.abs(np.diff(w300)).sum()
    features = dict(x_risk=float(risk), x_dist_return=(mid[i]-target_zone)*side+1.,
                    x_side=int(side), x_spread=ask[i]-bid[i],
                    lag_min=(decision-tp_ns)/(60*NS), age_sec=(decision-int(t[left+start]))/NS,
                    active_at_origin=int(start<=i0), x_range300=np.ptp(w300),
                    x_move60=(w60[-1]-w60[0])*side,
                    x_eff300=abs(w300[-1]-w300[0])/path if path else 0.,
                    x_near60=np.mean(np.abs(w60-target_zone)<=1.))
    return decision, features


def load_model(directory=OUT):
    path = Path(directory)
    receipt = json.loads((path / "freeze.json").read_text(encoding="utf-8"))
    if digest(path / "close.joblib") != receipt["model_sha256"]:
        raise ValueError("frozen model checksum mismatch")
    return joblib.load(path / "close.joblib")


def score_close(estimator, features):
    """Expected improvement over HOLD in structural R; request CLOSE when strictly positive."""
    if set(features) != set(FEATURES):
        raise ValueError("invalid first-stall input schema")
    row = pd.DataFrame([features], columns=FEATURES, dtype=float)
    if not np.isfinite(row.to_numpy()).all():
        raise ValueError("unsupported first-stall input")
    with threadpool_limits(1):
        return float(estimator.predict(row)[0])


def training_mask(data, cutoff):
    return (data.protected_live & data.visit_ns.lt(cutoff) & data.risk.gt(0)
            & data.close_inc.notna() & data.hold_inc.notna()
            & data.decision_fill_ns.gt(data.visit_ns) & data.cap_exec_ns.gt(data.visit_ns)
            & data.decision_fill_ns.lt(cutoff) & data.cap_exec_ns.lt(cutoff))


def fit(data, cutoff):
    ready = data.loc[training_mask(data, cutoff)]
    if ready.empty:
        raise ValueError("no matured paired outcomes before cutoff")
    target = (ready.close_inc-ready.hold_inc)/ready.risk
    estimator = HistGradientBoostingRegressor(max_iter=16, learning_rate=.1, max_leaf_nodes=7,
                                             min_samples_leaf=35, l2_regularization=2.,
                                             early_stopping=False, random_state=857)
    estimator.fit(ready.loc[:, FEATURES].astype(float), target)
    return estimator, ready


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def historical_rows():
    fields = ["episode_id", "date", "visit_ns", "selected", *FEATURES]
    visits = pd.read_parquet(INPUT/"visits.parquet", columns=fields,
                             filters=[("visit", "=", 1), ("visit_ns", "<", CUTOFF)])
    money = pd.read_parquet(INPUT/"value_paths.parquet", columns=[
        "episode_id", "checkpoint_ns", "protected_live", "risk", "hold_inc", "close_inc",
        "decision_fill_ns", "cap_exec_ns"], filters=[("checkpoint_ns", "<", CUTOFF)])
    rows = visits.merge(money, on="episode_id", validate="one_to_one")
    if len(rows)!=len(visits) or not rows.visit_ns.eq(rows.checkpoint_ns).all():
        raise ValueError("unmatched decision clock in historical supervision")
    np.testing.assert_allclose(rows.risk, rows.x_risk)
    if not np.isfinite(rows.loc[:, FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("historical model inputs must have full prefix support")
    return rows


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    data = historical_rows()
    with threadpool_limits(1):
        estimator, mature = fit(data, CUTOFF)
        live = data[data.protected_live & data.selected & data.date.ge("2026-06-01")].copy()
        live["month"] = live.date.str.slice(0, 7)
        live["score_R"] = np.nan
        for month, rows in live.groupby("month", sort=True):
            cutoff = pd.Timestamp(month+"-01", tz="UTC").value
            model, _ = fit(data, cutoff)
            live.loc[rows.index, "score_R"] = model.predict(rows.loc[:, FEATURES].astype(float))
    if not np.isfinite(live.score_R).all():
        raise ValueError("incomplete historical calibration predictions")
    live["side"] = live.x_side.astype(int)
    live["early"] = live.lag_min <= 5
    live["wide"] = live.x_spread / live.x_risk >= .25
    live["close"] = live.score_R > 0.
    rates = live.groupby(["side", "early", "wide"]).close.agg(n="size", closes="sum").reset_index()
    rates.to_csv(OUT/"calibration_rates.csv", index=False)
    live[["episode_id","date","visit_ns","side","early","wide","score_R","close"]].to_parquet(
        OUT/"calibration_prefixes.parquet", index=False)
    joblib.dump(estimator, OUT/"close.joblib", compress=3)
    receipt = dict(features=list(FEATURES), threshold_R=0., cutoff_ns=int(CUTOFF),
                   target="(CLOSE incremental USD/oz minus protected HOLD incremental USD/oz) / structural R",
                   first_date=mature.date.min(), last_date=mature.date.max(), fitted_pairs=len(mature),
                   fitted_dates=mature.date.nunique(), latest_known_label_ns=int(mature[
                       ["decision_fill_ns","cap_exec_ns"]].max().max()),
                   calibration="Monthly expanding predictions on selected live historical parents June through Sep 1",
                   calibration_rows=len(live), calibration_closes=int(live.close.sum()),
                   model_sha256=digest(OUT/"close.joblib"), schema="first_stall_v1",
                   rate_table_sha256=digest(OUT/"calibration_rates.csv"),
                   training_source_sha256={name:digest(INPUT/name) for name in ("visits.parquet","value_paths.parquet")})
    (OUT/"freeze.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    freeze()
