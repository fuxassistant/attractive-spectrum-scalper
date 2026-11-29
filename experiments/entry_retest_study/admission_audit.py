"""Trace the actual archived XAU M1 membership bit upstream of this GC retest study."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.entry_retest_study.paths import parent

RUN = ROOT/"research_results"
BASE = RUN/"gc_session_trend_20261124/data"
OUT = RUN/"entry_retest_study/admission"
REF = ROOT/"data/derived/full_mbo_v1/reference"
NS = 10**9
MINUTE = 60*NS
KEY = ["signal_ns", "scale", "family"]
SPEC = importlib.util.spec_from_file_location("native_renko_builder", BASE/"build.py")
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


def open_bit(minutes, indices):
    j = minutes.searchsorted(indices)
    return (j < len(minutes)) & (minutes[np.minimum(j,len(minutes)-1)] == indices)


def read_gate(utc, record, minutes, expected_sha):
    feat = Path(record["features"])
    manifest = json.loads((feat/"manifest.json").read_text())
    assert manifest["calendar"]["sha256"] == expected_sha
    f = pd.read_parquet(feat/"features.parquet", columns=["t_ns","available_ns","epoch","entry_allowed",
        "scheduled_closed","reference_observed_open","admissible","routing_admissible","source_day_degraded"])
    s = pd.read_parquet(Path(record["market"])/"seconds.parquet",columns=["t_ns","available_ns","epoch","valid"])
    assert f[["t_ns","available_ns","epoch"]].equals(s[["t_ns","available_ns","epoch"]])
    m = f.t_ns.to_numpy()//MINUTE
    ref = open_bit(minutes,m)
    np.testing.assert_array_equal(ref, f.reference_observed_open)
    np.testing.assert_array_equal(~ref, f.scheduled_closed)
    quality = s.valid & ~f.source_day_degraded & (f.available_ns-f.t_ns).le(NS)
    np.testing.assert_array_equal(quality & ref, f.admissible)
    times = pd.to_datetime(f.t_ns,unit="ns",utc=True)
    london = times.dt.tz_convert("Europe/London")
    ny = times.dt.tz_convert("America/New_York")
    f["other_ok"] = quality & f.routing_admissible & london.dt.hour.ge(8) & ny.dt.hour.lt(17) & london.dt.dayofweek.lt(5)
    f["otherwise_valid_except_condition"] = (s.valid & (f.available_ns-f.t_ns).le(NS) & f.routing_admissible
        & london.dt.hour.ge(8) & ny.dt.hour.lt(17) & london.dt.dayofweek.lt(5) & ref)
    np.testing.assert_array_equal(f.other_ok & ref, f.entry_allowed)
    f["previous"] = open_bit(minutes,m-1)
    f["reference_minute"] = m
    return f.sort_values("available_ns",kind="stable")


def attach(rows, gate, minutes):
    sig = rows.signal_ns.to_numpy()
    idx = gate.available_ns.to_numpy().searchsorted(sig, side="right")-1
    assert (idx >= 0).all()
    g = gate.iloc[idx]
    assert (sig-g.available_ns.to_numpy() <= 2*NS).all() and g.other_ok.all()
    assert (rows.epoch.to_numpy() == g.epoch.to_numpy()).all()
    m = g.reference_minute.to_numpy()
    which = sig//MINUTE
    # On otherwise eligible rows, a signal can only be in the feature minute or the next one.
    assert np.isin(which-m,[0,1]).all()
    return rows[["date","utc_date",*KEY]].assign(feature_ns=g.t_ns.to_numpy(),
        feature_publication=g.available_ns.to_numpy(), historical=g.entry_allowed.to_numpy(),
        prior_at_feature=g.previous.to_numpy(), prior_at_signal=open_bit(minutes,which-1),
        reference_nominal_close_ns=(m+1)*MINUTE, incomplete_at_signal=which==m)


def rescore(addition, archived, weekly_name):
    """Rebuild that one week's frozen parent and check the historical forecasts."""
    weekly = RUN/"gc_weekly_sequence_20261124"
    data = weekly/"data"
    schema = json.loads((data/"schema.json").read_text())
    names = schema["static_names"]
    fold = next(x for x in json.loads((data/"folds.json").read_text()) if x["test_start"] == weekly_name)
    # The historical race script imports the weekly builder as bare 'build'. Load it explicitly.
    def module(name,path):
        spec = importlib.util.spec_from_file_location(name,path)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result
    feature_source = module("static_feature_builder",BASE.parent/"features/build_features.py")
    weekly_source = module("weekly_builder_for_admission",data/"build.py")
    with patch.dict(sys.modules,{"build":weekly_source}):
        race = module("race_for_admission",weekly/"race/train.py")
    old = pd.read_parquet(data/"meta.parquet",columns=["origin_id","date","family","scale","signal_ns","session_bucket"])
    with np.load(data/"arrays.npz") as pack:
        old = pd.concat([old,pd.DataFrame(pack["static"],columns=names)],axis=1)
        old["external"] = pack["p_break"]
        old["reach"],old["direction"] = pack["y_reach"][:,1],pack["y_dir"][:,1]
    labels = pd.read_parquet(data/"race_labels.parquet")
    np.testing.assert_array_equal(labels.origin_id,old.origin_id)
    old["k"] = labels.race_class
    old["base"] = old.scale.astype(int).astype(str)+"/"+old.family
    old["session"] = old.session_bucket
    known = old.iloc[:fold["train_stop"]].query("k>=0")
    assert labels.loc[known.index,"race_maturity_ns"].max() < old.signal_ns.iloc[fold["test_start_idx"]]
    with threadpool_limits(limits=1):
        predictor = race.classifier(known,[*names,"external"],"k")
    test = old.iloc[fold["test_start_idx"]:fold["test_stop"]].copy()
    # Verify new feature reconstruction for every archived proposal of that date.
    neighbors = archived.loc[archived.date.eq(addition.date.iloc[0]) & archived.origin_id.isin(test.origin_id)]
    add = addition.copy()
    build.add_previous(add,pd.read_csv(BASE/"sessions.csv"))
    add["origin_id"] = -1
    g = pd.concat([neighbors,add],ignore_index=True)
    bars = pd.read_parquet(BASE.parent/"features/minutes.parquet")
    features = feature_source.generate(g,bars)
    features = features.drop(columns=feature_source.KEYS)
    g = pd.concat([g,features],axis=1)
    g["m_confirmation"]=g.family.map({"trend2":2,"trend3":3})
    g["m_scale"],g["m_side"] = g.scale,g.side
    match = test.set_index("origin_id").loc[neighbors.origin_id]
    x = g[names].to_numpy(np.float32)
    np.testing.assert_allclose(x[:-1],match[names].to_numpy(np.float32),equal_nan=True)
    break_classifier = joblib.load(data/"break_models"/(weekly_name+".joblib"))
    with threadpool_limits(limits=1):
        g["external"] = break_classifier.predict_proba(g[schema["break_features"]].to_numpy(np.float32))[:,1].astype("float32")
    np.testing.assert_allclose(g.external.iloc[:-1],match.external,equal_nan=True,atol=1e-7)
    extra = g.iloc[[-1]].copy()
    extra["base"] = extra.scale.astype(int).astype(str)+"/"+extra.family
    extra["session"] = extra.session_bucket
    batch=pd.concat([test,extra],ignore_index=True)
    grid=batch[["base","session"]].iloc[np.arange(len(batch)).repeat(6)].reset_index(drop=True)
    grid["k"]=np.tile(np.arange(6),len(batch))
    with threadpool_limits(limits=1):
        P = race.race_prob(predictor,batch[[*names,"external"]].astype("float32"))
    reach = race.conditional(known,grid,"reach")
    direction = race.conditional(known,grid,"direction")
    reach[:,[0,1,3,4]]=1.;reach[:,5]=0.
    direction[:,[0,3]]=1.;direction[:,[1,4]]=0.
    scores = race.predict_values(P,reach,direction,reach,direction,batch.scale.to_numpy())["p_follow"]
    expected = pd.read_parquet(weekly/"race/weekly"/(weekly_name+".parquet")).query("variant=='race_tree'")
    expected = expected.set_index("origin_id").loc[test.origin_id]
    np.testing.assert_allclose(scores[:-1],expected.p_follow,atol=1e-10,rtol=0)
    return dict(p_follow=float(scores[-1]), rare_gate=bool(abs(scores[-1]-.5)>=.05),
                external_break=float(extra.external.iloc[0]), week=weekly_name,
                neighboring_states_verified=len(match),archived_week_scores_verified=len(test),
                max_score_error=float(np.abs(scores[:-1]-expected.p_follow).max()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    minutes = np.load(REF/"observed_minutes.npy")
    manifest = json.loads((REF/"manifest.json").read_text())
    digest = sha256((REF/"observed_minutes.npy").read_bytes()).hexdigest()
    assert digest == manifest["sha256"]
    catalog = parent.historical.archive.replay.source_catalog()
    opp = pd.read_parquet(BASE/"opportunities.parquet")
    ledger = pd.read_parquet(RUN/"gc_weekly_sequence_20261124/evaluation/ledger.parquet",columns=["origin_id"])
    rare = pd.read_parquet(OUT.parent/"paths.parquet",columns=["origin_id","retest_ns","context_threshold"])
    days = sorted(opp.date.unique())
    by_utc = {k:v for k,v in opp.groupby("utc_date")}
    selected, candidates, file_rows = [], set(), []
    for utc, (record, _) in sorted(catalog.items()):
        g = read_gate(utc,record,minutes,digest)
        if utc in by_utc:
            rows = by_utc[utc]
            keep = attach(rows,g,minutes).assign(origin_id=rows.origin_id.to_numpy())
            assert keep.historical.all()
            selected.append(keep)
        # Outside this set switching source minutes cannot change eligibility, even on hidden candidates.
        mask = g.other_ok & (g.reference_observed_open != g.previous)
        t = g.loc[mask,"available_ns"].to_numpy()
        if len(t):
            for day in days:
                low,high = parent.historical.archive.session_hours.session_bounds_ns(day)
                if ((t < high) & (t+2*NS >= low)).any():
                    candidates.add(day)
        file_rows.append(dict(utc=utc,rows=len(g),otherwise_eligible_differing_rows=int(mask.sum())))
        file_rows[-1]["source_day_degraded_rows"] = int(g.source_day_degraded.sum())
    selected = pd.concat(selected,ignore_index=True)
    assert len(selected)==len(opp) and selected.origin_id.is_unique
    native_capture = build.capture
    raw_rows = []
    additions = []
    for day in sorted(candidates):
        source_gates = {}
        def capture(catalog,utc,lo,hi):
            q,_,_,tr,sel = native_capture(catalog,utc,lo,hi)
            g = read_gate(utc,catalog[utc][0],minutes,digest)
            source_gates[utc] = g
            adm = g[["available_ns","epoch","other_ok"]].rename(columns={"other_ok":"entry_allowed"})
            return q,adm,adm,tr,sel
        with patch.object(build,"capture",capture):
            rows = pd.DataFrame(build.day_rows(day,catalog)[0])
        if len(rows):
            mapped = pd.concat([attach(v,source_gates[u],minutes) for u,v in rows.groupby("utc_date")])
            a = set(opp.loc[opp.date==day,KEY].itertuples(index=False,name=None))
            b = set(mapped.loc[mapped.historical,KEY].itertuples(index=False,name=None))
            assert a==b
            raw_rows.append(mapped)
            added = mapped[~mapped.historical & mapped.prior_at_signal]
            if len(added):
                additions.append(rows.merge(added[KEY],on=KEY,validate="one_to_one"))
    raw = pd.concat(raw_rows,ignore_index=True) if raw_rows else selected.iloc[:0].copy()
    variants = {}
    changes = []
    for field in ["prior_at_signal","prior_at_feature"]:
        alter = raw[raw.historical != raw[field]].copy()
        changes.append(alter.assign(alternative=field))
        variants[field] = dict(removed=int(alter.historical.sum()),added=int((~alter.historical).sum()))
    facts = {}
    for label, ids in [("all_four_mechanics",opp.origin_id),("44_week_ledger",ledger.origin_id),
                       ("rare_2500",rare.origin_id),("selected_entry",rare[rare.context_threshold.ne(0)].origin_id),
                       ("retest",rare[rare.retest_ns.ge(0)].origin_id)]:
        h = selected[selected.origin_id.isin(ids)]
        assert len(h)==len(ids)
        facts[label] = dict(rows=len(h),spot_minute_still_open=int(h.incomplete_at_signal.sum()),
                            removed_previous_closed=int((~h.prior_at_signal).sum()),
                            median_seconds_to_nominal_M1_close=float(((h.reference_nominal_close_ns-h.signal_ns)/NS).median()))
    pd.concat(changes,ignore_index=True).to_csv(OUT/"changed_candidates.csv",index=False)
    pd.DataFrame(file_rows).to_csv(OUT/"source_counts.csv",index=False)
    selected.to_parquet(OUT/"archived_signals.parquet",index=False)
    augmented = pd.concat([opp,*additions],ignore_index=True).sort_values(KEY).reset_index(drop=True)
    admitted_ids, extras = [], []
    for _,g in augmented.groupby(["scale","family"]):
        free = -1
        for row in g.itertuples():
            if row.signal_ns < free:
                continue
            free = row.exit_ns if row.exit_ns>=0 else row.signal_ns+901*NS
            if pd.notna(row.origin_id):
                admitted_ids.append(int(row.origin_id))
            else:
                extras.append(dict(date=row.date,clock=str(pd.Timestamp(row.signal_ns,tz="UTC")),
                    family=row.family,scale=row.scale,side=row.side,exit_reason=row.exit_reason,
                    cash_follow=float(row.follow) if np.isfinite(row.follow) else None))
    old_ids=set(opp.loc[opp.fixed_slot,"origin_id"])
    if additions:
        pd.concat(additions,ignore_index=True).to_parquet(OUT/"added_raw.parquet",index=False)
    outside = []
    raw_manifest = json.loads((REF.parent/"manifest.json").read_bytes())["captures"]
    for rec in raw_manifest:
        s = rec["entry"]["selection"]
        if s["source_condition"] != "available" and rec["status"]=="COMPLETE":
            gate = read_gate(s["date"],rec,minutes,digest)
            assert gate.source_day_degraded.all() and not gate.entry_allowed.any()
            outside.append(dict(capture=rec["key"],date=s["date"],symbol=s["symbol"],
                     context_only=s["context_only"],rows=len(gate),
                     otherwise_allowed=int(gate.otherwise_valid_except_condition.sum())))
    pd.DataFrame(outside).to_csv(OUT/"excluded_source_quality.csv",index=False)
    summary = dict(captures=len(file_rows),feature_rows=sum(v["rows"] for v in file_rows),
        otherwise_eligible_differing_rows=sum(v["otherwise_eligible_differing_rows"] for v in file_rows),
        reenumerated_dates=sorted(candidates),audited_groups=facts,raw_changes=variants,
        fixed_slot_removed=len(old_ids-set(admitted_ids)),fixed_slot_restored=len(set(admitted_ids)-old_ids),
        fixed_slot_new=extras,
        source_day_degraded_rows=sum(x["source_day_degraded_rows"] for x in file_rows),
        archive_degraded_captures=len(outside), archive_degraded_rows=sum(x["rows"] for x in outside),
        archive_otherwise_allowed_rows_lost_to_condition=sum(x["otherwise_allowed"] for x in outside),
        reference_source=manifest["source"],reference_digest=digest,
        conclusion="Minute membership is historical coverage; an in-minute quote or publisher heartbeat is not established by this M1 archive.")
    if len(extras)==1:
        summary["added_frozen_forecast"] = rescore(pd.concat(additions,ignore_index=True),opp,"2025-12-29")
    (OUT/"receipt.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
