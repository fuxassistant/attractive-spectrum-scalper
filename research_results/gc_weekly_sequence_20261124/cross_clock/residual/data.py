"""October paired native paths and entry-time-only tensor selection for the real-minus-mirror task."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
CROSS = HERE.parent
RUN = CROSS.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "numba_cache"))
sys.path.insert(0, str(RUN.parents[1]))
sys.path.insert(0, str(CROSS))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


replay = module("paired_native_mirror", CROSS/"mirror/replay.py")
marks = module("prefix_native_late", CROSS/"late/marks.py")
NS = 10**9
GEOMETRY = ["grid_init","align","log_coarse_age","dist_next_follow","dist_next_reverse","geometry"]
OUTCOMES = ["real_exit","mirror_exit","real_follow","real_opp","mirror_follow","mirror_opp"]


def october_day(day_and_rows, cat, initial):
    date, group = day_and_rows
    lo, hi = replay.archive.session_hours.session_bounds_ns(date)
    pieces = []
    for utc, candidates in group.groupby("utc_date"):
        raw = pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet", columns=replay.archive.QCOL,
                            filters=[("available_ns",">=",lo),("available_ns","<",hi)], use_threads=False)
        source = {c:raw[c].to_numpy() for c in raw.column_names}
        distinct = np.r_[np.diff(source["available_ns"]) != 0, True]
        source = {c:arr[distinct] for c,arr in source.items()}
        segments = {source["available_ns"][a]:(a,b) for a,b in replay.archive.runs(source)}
        for start, g in candidates.groupby("segment_start"):
            a,b = segments[start]
            t, bid, ask = [source[c][a:b] for c in ["available_ns","bid_nano","ask_nano"]]
            zero = int(initial.loc[(date,g.symbol.iloc[0])])
            out = replay.one_segment(g,t,bid,ask,zero)
            pieces.extend(out)
    result = pd.DataFrame(pieces).merge(group, on="origin_id",validate="one_to_one")
    np.testing.assert_array_equal(result.real_exit, result.exit_5)
    np.testing.assert_allclose(result.real_follow, result.follow_5, rtol=0, atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(result.real_opp, result.opp_5, rtol=0, atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(result.real_timer_f,result.mirror_timer_i,atol=1e-12,equal_nan=True)
    return result


def main():
    small = RUN/"small_bricks"
    meta = pd.read_parquet(small/"meta.parquet",columns=["origin_id","symbol"])
    slot = marks.slots().merge(meta,on="origin_id",validate="1:1").rename(columns={"alignment_5":"align"})
    init = slot[slot.fold_id < 0].copy()
    assert len(init)==1461 and init.date.max()=="2025-10-31"
    dest = HERE/"october_mirror.parquet"
    if not dest.exists():
        cat = replay.archive.replay.source_catalog()
        prices = pd.read_csv(replay.OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
        groups = list(init.groupby("date"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            initial = pd.concat(list(pool.map(lambda pair:october_day(pair,cat,prices),groups)),ignore_index=True)
        initial.to_parquet(dest,index=False)
    early = pd.read_parquet(dest)
    assert early.origin_id.is_unique and set(early.origin_id)==set(init.origin_id)
    late = pd.read_parquet(CROSS/"mirror/paths.parquet")
    keys = ["origin_id","grid_init","dist_next_follow","dist_next_reverse","geometry",*OUTCOMES]
    pair = pd.concat([early[keys],late[keys]],ignore_index=True)
    frame = slot.merge(pair,on="origin_id",validate="1:1").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    assert len(frame)==16262 and frame.fold_id.ge(0).sum()==14801
    np.testing.assert_array_equal(frame.real_exit,frame.exit_5)
    for a,b in [("real_follow","follow_5"),("real_opp","opp_5")]:
        np.testing.assert_allclose(frame[a],frame[b],atol=1e-12,equal_nan=True)
    frame["log_coarse_age"] = np.log1p(frame.age_5)
    for stem in ("real","mirror"):
        frame[stem+"_drift"] = (frame[stem+"_follow"] - frame[stem+"_opp"])/2
        frame[stem+"_cost"] = -(frame[stem+"_follow"] + frame[stem+"_opp"])/2
    frame["midnull"] = (frame.real_drift + frame.mirror_drift)/2
    frame["residual"] = (frame.real_drift - frame.mirror_drift)/2
    frame["paired"] = frame.real_drift.notna() & frame.mirror_drift.notna()
    frame["material"] = np.maximum(frame.real_follow, frame.real_opp).ge(1.).where(frame.real_drift.notna()).astype(float)
    frame["mature_ns"] = np.where(frame.paired,np.maximum(frame.real_exit,frame.mirror_exit),-1)
    np.testing.assert_allclose(frame.real_drift[frame.paired],(frame.midnull+frame.residual)[frame.paired])
    frame.to_parquet(HERE/"rows.parquet",index=False)
    bank = np.load(small/"arrays.npz")
    source = bank["origin_id"]
    assert len(source)==len(set(source))
    ix = pd.Index(source).get_indexer(frame.origin_id)
    assert (ix>=0).all()
    risk = np.load(RUN/"small_models/early_risk.npz")
    np.testing.assert_array_equal(source,risk["origin_id"])
    cfg = json.loads((small/"schema.json").read_text())
    fields = cfg["static_names"] + GEOMETRY
    static = np.column_stack([bank["static"][ix],frame[GEOMETRY].to_numpy(np.float32)]).astype(np.float32)
    sequence = bank["seq"][ix]
    np.savez(HERE/"inputs.npz",origin_id=frame.origin_id.to_numpy(),static=static,seq=sequence,
             prior=risk["p"][ix],fast_y=risk["y"][ix])
    folds = []
    for j, g in frame[frame.fold_id>=0].groupby("fold_id"):
        mask = frame.signal_ns <= g.signal_ns.min()-31*60*NS
        assert (frame.loc[mask,"mature_ns"]<g.signal_ns.min()).all()
        folds.append(dict(fold=int(j),start=int(g.index.min()),stop=int(g.index.max()+1),train=int(mask.sum()),
                          time=int(g.signal_ns.min()),last_train_maturity=int(frame.loc[mask,"mature_ns"].max())))
    (HERE/"layout.json").write_text(json.dumps(dict(fields=fields,channels=cfg["channels"],risk="small_models/early_risk.npz; causal prior for fast small-grid reversal",
        folds=folds,initial=len(init),test=len(late)),indent=2),encoding="utf-8")
    print("ready",len(frame),len(init),int(frame.paired.sum()),static.shape,sequence.shape,flush=True)


if __name__=="__main__":
    main()
