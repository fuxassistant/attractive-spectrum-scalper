"""Independent parity against the original Re200 and truncated-price-prefix verification."""
from pathlib import Path
import hashlib
import json
import argparse

import numpy as np
import pandas as pd
from build_small import HERE, RUN, OLD, STATIC, CHANNELS, LABELS, collect, sources, fixed


DATES = ["2025-10-02","2026-01-27","2026-06-11","2026-08-31"]
IDS = ["signal_ns","scale","family","side","symbol"]


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def parity(day,cat,sessions,minutes,base,paths):
    rebuilt,_ = collect(day,cat,sessions,minutes,scales=[2.])
    keep = base[(base.date==day)&base.scale.eq(2)&base.fixed_slot]
    old = keep.merge(paths,on="origin_id",validate="one_to_one",suffixes=("","_path")).sort_values(IDS)
    new = rebuilt.sort_values(IDS)
    assert list(old[IDS].itertuples(index=False,name=None)) == list(new[IDS].itertuples(index=False,name=None))
    for field in ["signal_ns","entry_ns","exit_ns","segment_start","exit_reason","epoch","maturity_15_ns","x_spread"]:
        np.testing.assert_array_equal(old[field],new[field])
    compare = {"cash_follow":old.follow, "cash_invert":np.where(old.side.eq(1),old.short,old.long),
               "y_dir":np.where(old.first_15.isin(["up","down"]),old.first_15.eq("up")==old.side.eq(1),np.nan),
               "y_reach":np.where(old.first_15.isin(["up","down"]),1,np.where(old.first_15.eq("none"),0,np.nan)),
               "y_break":np.where(old.exit_ns.ge(0),old.exit_reason.eq("reverse"),np.nan),
               "run_log_volume":old.x_log_volume,"run_aggressor":old.x_flow,
               "run_log_contracts_per_dollar":np.log1p(old.x_contracts_per_dollar),
               "run_log_seconds":old.x_run_seconds, "stretch_re":old.x_stretch,
               "day_progress_re":old.x_today_progress, "day_position":old.x_position}
    for k,expected in compare.items():
        np.testing.assert_allclose(new[k].to_numpy(),np.asarray(expected),atol=1e-6,rtol=1e-5,equal_nan=True)
    return len(new)


def prefixes(day,cat,sessions,minutes):
    path=HERE/"days"/(day+".parquet")
    full=pd.read_parquet(path)
    bank=np.load(path.with_suffix(".npz"))
    # Stop after the median publication. Every pre-cutoff packet, including ties, must match.
    at=int(full.signal_ns.iat[len(full)//2])
    small,seq=collect(day,cat,sessions,minutes,cutoff=at)
    expected=full[full.signal_ns<=at].reset_index(drop=True)
    same=["signal_ns","scale","family","side","symbol","mid","x_spread","seq_start_ns","seq_end_ns","session_bucket"]
    assert list(expected[same].itertuples(index=False,name=None)) == list(small[same].itertuples(index=False,name=None))
    np.testing.assert_allclose(bank["seq"][:len(small)],seq,rtol=1e-6,atol=1e-6,equal_nan=True)
    np.testing.assert_allclose(bank["static"][:len(small)],small[STATIC].to_numpy(np.float32),
                               rtol=1e-6,atol=1e-6,equal_nan=True)
    assert int(small.signal_ns.max()) == at
    return len(small)


def full_check():
    meta=pd.read_parquet(HERE/"meta.parquet")
    bank=np.load(HERE/"arrays.npz")
    folds=json.loads((HERE/"folds.json").read_text())
    assert meta.signal_ns.is_monotonic_increasing and meta.origin_id.is_unique
    np.testing.assert_array_equal(meta.origin_id,bank["origin_id"])
    assert len(folds)==44 and (meta.fold_id<0).sum()==folds[0]["train_stop"]
    assert meta.date[meta.fold_id<0].min()=="2025-10-01" and meta.date[meta.fold_id<0].max()=="2025-10-31"
    for w in folds:
        check=meta.iloc[w["test_start_idx"]:w["test_stop"]]
        assert (check.fold_id==w["fold_id"]).all()
        assert meta.label_available_ns.iloc[:w["train_stop"]].max()<check.signal_ns.min()
        assert meta.signal_ns.iloc[w["train_stop"]-1]+31*60*10**9<=check.signal_ns.min()
    assert np.array_equal(meta.signal_ns,meta.seq_end_ns)
    assert (meta.seq_start_ns<=meta.seq_end_ns).all() and (meta.seq_start_ns>=meta.segment_start).all()
    with np.load(HERE/"initial/arrays.npz") as early:
        for key in ["origin_id","static","seq",*LABELS]:
            np.testing.assert_array_equal(early[key],bank[key][:len(early["origin_id"])])
    seq=bank["seq"]
    valid=seq[:,:,-1]
    assert np.isin(valid,[0,1]).all() and (np.diff(valid,axis=1)>=0).all()
    np.testing.assert_array_equal(seq[:,-1,0],np.ones(len(seq)))
    np.testing.assert_array_equal(bank["static"][:,STATIC.index("x_spread")],meta.x_spread.to_numpy(np.float32))
    assert np.all(np.isnan(seq[:,:,:-1][valid==0]))
    f=bank["cash_follow"]; o=bank["cash_invert"]
    known=np.isfinite(f)
    np.testing.assert_array_equal(known,np.isfinite(o))
    np.testing.assert_array_equal(known,meta.exit_ns.ge(0))
    assert np.all((f+o)[known]<0)
    assert np.array_equal(np.isfinite(bank["y_dir"]),bank["y_reach"]==1)
    for _,g in meta.groupby(["scale","family"]):
        slot,_=fixed(g.signal_ns.to_numpy(),g.exit_ns.to_numpy(),-1)
        assert slot.all()
    return dict(rows=len(meta),outer=int(meta.fold_id.ge(0).sum()),weeks=len(folds),days=meta.date.nunique(),
                known_outer=int((known&meta.fold_id.ge(0)).sum()),channel_names=CHANNELS,
                all_twelve_packets=int((valid.sum(axis=1)==12).sum()),min_packets=int(valid.sum(axis=1).min()),
                history_span_median_s=float(np.median((meta.signal_ns-meta.seq_start_ns)/1e9)),
                partial_prefix_array_equal=True, files={s:sha_file(HERE/s) for s in ["arrays.npz","meta.parquet","schema.json","folds.json"]})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    cat,sessions,minutes=sources()
    base=pd.read_parquet(OLD/"data/opportunities.parquet")
    paths=pd.read_parquet(RUN.parent/"gc_break_risk_20261124/data/paths.parquet",
                          columns=["origin_id","maturity_15_ns","first_15"])
    selected=DATES[:1] if args.smoke else DATES
    catalog_rows=pd.read_csv(OLD/"data/sources.csv")
    for source in catalog_rows.itertuples():
        rec,trades=cat[source.utc_date]
        assert source.capture==rec["key"]==trades["capture"]
        assert source.bbo_sha256==rec["market_payloads"]["quotes.parquet"]
        assert source.trades_sha256==trades["file"]["sha256"] and source.admission_sha256==rec["feature_sha256"]
        assert int(source.selector_ns)==int(rec["entry"]["selection"]["selection_available_ns"])
    report=dict(re200_parity={},small_causal_prefixes={}, verified_source_catalog_rows=len(catalog_rows),
                upstream_sha256={s:sha_file(OLD/s) for s in
                                 ["data/sessions.csv","data/sources.csv","features/minutes.parquet"]})
    for day in selected:
        report["re200_parity"][day]=parity(day,cat,sessions,minutes,base,paths)
        report["small_causal_prefixes"][day]=prefixes(day,cat,sessions,minutes)
        print(day,report["re200_parity"][day],report["small_causal_prefixes"][day],flush=True)
    if not args.smoke:
        report.update(full_check())
    name="verification_smoke.json" if args.smoke else "verification.json"
    (HERE/name).write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":main()
