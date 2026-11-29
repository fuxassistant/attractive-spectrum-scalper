"""Independent native-quote reference for the trailing stop experiment.

The path solver uses a quote timeline augmented with explicit order-arrival,
stop-grace, age and forced-liquidation clocks. It does not import the execution
kernel or the builder.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.amplitude_oracle_v1.verify import NS, ROOT, _admission, _native, _prefix_checks, STATUS, REASON
from spectrum.market.calendar import MarketCalendar


@dataclass(frozen=True)
class Order:
    side: int
    trigger: float
    confirmation: float
    target: float
    stop: float
    risk: float
    horizon_s: int = 540


@dataclass(frozen=True)
class Stop:
    grace_s: float
    extra_adverse: float
    activation_R: float
    trail_R: float
    breakeven_R: float
    min_age_s: float


def _entry(t,b,a,origin,order,ttl_ns,latency_ns):
    origin_i = int(t.searchsorted(origin,side="right")-1)
    if origin_i < 0 or origin > t[-1]:
        return "UNKNOWN","NO_ANCHOR",None
    cutoff = origin+ttl_ns
    last = t.searchsorted(cutoff,side="right")
    z = order.side * ((b[origin_i:last]+a[origin_i:last])/2-order.trigger)
    armed = np.flatnonzero(z>0)
    touched = np.flatnonzero(z<=0)
    if len(armed):
        touched = touched[touched>armed[0]]
    else:
        touched = []
    if len(touched):
        signal = int(touched[0])
        if order.confirmation:
            returns = np.flatnonzero((z >= order.confirmation)&(np.arange(len(z))>signal))
            signal = int(returns[0]) if returns.size else None
        if signal is not None:
            fill = int(t[origin_i+signal])+latency_ns
            if fill>cutoff:
                return "MISSED","TTL_LATENCY",None
            if fill>t[-1]:
                return "UNKNOWN","TAPE_END",None
            return "OPEN",None,fill
    if t[-1]<cutoff:
        return "UNKNOWN","TAPE_END",None
    return "NO_ENTRY","NO_CONFIRM" if len(touched) else "NO_TOUCH",None


def _ratchet(signed_mark, signed_entry, risk, plan, tick, fee):
    desired = math.ceil((signed_mark-plan.trail_R*risk)/tick - 1e-8)
    cap = math.floor((signed_mark-tick)/tick + 1e-8)
    if math.isfinite(plan.breakeven_R):
        floor = math.ceil((signed_entry+fee+plan.breakeven_R*risk)/tick - 1e-8)
        if floor > cap:
            return None
        desired = max(floor,desired)
    return min(desired,cap)*tick


def replay(tape, origin, order, plan, tick=.10, fee=.30, latency_ns=100_000_000,
           ttl_s=120, end_ns=None):
    """Independently execute a single counterfactual. Ties must be final books."""
    if tape is None:
        return dict(status="UNKNOWN")
    t,bid,ask = tape
    ttl = int(ttl_s*NS) if end_ns is None else min(int(ttl_s*NS),end_ns-origin)
    if ttl<=latency_ns:
        return dict(status="MISSED",reason="NO_HOLD_TIME")
    status, reason, entry = _entry(t,bid,ask,origin,order,ttl,latency_ns)
    if status!="OPEN":
        return dict(status=status,reason=reason)
    if entry==end_ns:
        return dict(status="MISSED",reason="NO_HOLD_TIME")
    side = order.side
    opens, closes = (ask,bid) if side==1 else (bid,ask)
    pos = int(t.searchsorted(entry,side="right")-1)
    entry_px = float(opens[pos])
    age = entry+round(plan.min_age_s*NS)
    deadline = entry+int(round(order.horizon_s*NS))
    if end_ns is not None:
        deadline = min(deadline,end_ns)
    partial = dict(entry_price=entry_px,entry_offset_ns=entry-origin)
    active_stop = order.stop*side
    changes = []
    pending = None
    exit_order = None
    breached = None
    now = entry
    while now<=t[-1]:
        while pos+1<len(t) and t[pos+1]<=now:
            pos += 1
        mark = float(closes[pos])*side
        gain = mark-entry_px*side
        if now==deadline or (exit_order is not None and now==exit_order[0]):
            reason = "TIMEOUT" if now==deadline else exit_order[1]
            start = t.searchsorted(entry,side="right")-1
            path = (closes[start:pos+1]-entry_px)*side
            peaks = np.maximum.accumulate(np.maximum(0.,path))
            return dict(status="COMPLETE",reason=reason, **partial,
                        exit_price=float(closes[pos]),exit_offset_ns=now-origin,
                        hold_s=(now-entry)/NS,net=float(path[-1])-fee,
                        mae=max(0.,-float(path.min())),mfe=max(0.,float(path.max())),
                        giveback=float(np.max(peaks-path)),activated=bool(changes),
                        activation_offset_ns=changes[0]-origin if changes else -1,
                        stop_at_exit=active_stop*side,stop_updates=len(changes))
        if exit_order is None:
            penetration = active_stop-mark
            trigger = None
            if mark >= order.target*side:
                trigger = "TARGET"
            elif penetration >= (-1e-9 if changes else 0):
                if breached is None:
                    breached = now
                if plan.grace_s==0:
                    trigger = "TRAILING_STOP" if changes else "HARD_STOP"
                elif plan.extra_adverse>0 and penetration+1e-10>=plan.extra_adverse:
                    trigger = "TRAILING_EXTRA_ADVERSE" if changes else "EXTRA_ADVERSE"
                elif now>=breached+round(plan.grace_s*NS):
                    trigger = "TRAILING_GRACE_TIMER" if changes else "GRACE_TIMER"
            else:
                breached = None
            if trigger:
                exit_order = now+latency_ns,trigger
                pending = None
            elif pending is not None and now==pending[0]:
                if breached is None and mark-pending[1] >= tick-1e-9:
                    active_stop = pending[1]
                    changes.append(now)
                pending = None
            can_offer = (trigger is None and pending is None and breached is None and
                         plan.activation_R>=0 and now>=age and
                         (bool(changes) or gain-fee+1e-9>=plan.activation_R*order.risk))
            if can_offer:
                proposed = _ratchet(mark,side*entry_px,order.risk,plan,tick,fee)
                if proposed is not None and proposed>active_stop+1e-9:
                    pending = now+latency_ns,proposed
        clocks = [deadline]
        if pos+1<len(t):
            clocks.append(int(t[pos+1]))
        if exit_order is not None:
            clocks.append(exit_order[0])
        else:
            if now<age<deadline:
                clocks.append(age)
            if pending is not None:
                clocks.append(pending[0])
            if breached is not None and plan.grace_s:
                clocks.append(breached+round(plan.grace_s*NS))
        nxt = min(c for c in clocks if c>now)
        now = nxt
    return dict(status="UNKNOWN",**partial)


EXIT_REASONS = REASON + ("TRAILING_STOP", "TRAILING_GRACE_TIMER", "TRAILING_EXTRA_ADVERSE")


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.failed = Counter()
        self.examples = []

    def __call__(self, key, flag, example=None):
        ok = np.asarray(flag,dtype=bool)
        self.counts[key] += int(ok.size)
        if not ok.all():
            self.failed[key] += int(np.count_nonzero(~ok))
            if example is not None and len(self.examples)<40:
                self.examples.append(example)

    def record(self):
        return dict(status="FAIL" if self.failed else "PASS", checks=dict(self.counts),
                    failures=dict(self.failed),examples=self.examples)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _sources(cfg):
    base = ROOT/"data/derived/full_mbo_v1"
    manifest = json.loads((base/"manifest.json").read_text())
    adm = json.loads((base/"training_catalog.json").read_text())
    keys = {r["key"] for r in adm["captures"] if r["eligible"]}
    overlay = ROOT/".local_archive/research-2026-10-26/reports/full_mbo_v1/audit_20261016/training_admission_overlay.json"
    if overlay.exists():
        keys &= {r["key"] for r in json.loads(overlay.read_text())["captures"] if r["audit_eligible"]}
    grouped = {}
    for cap in manifest["captures"]:
        sel = cap["entry"]["selection"]
        if (cfg["start_date"] <= sel["date"] < cfg["end_exclusive"] and cap["status"]=="COMPLETE"
                and not sel["context_only"]):
            grouped.setdefault(sel["date"],[]).append(cap)
    return {dt:c[0] for dt,c in grouped.items() if len(c)==1 and c[0]["key"] in keys}


def _grade(check, y, col):
    r = y.risk_unit.round(8)
    if col == "strict_ok":
        eligible = (y.net.round(8)>= (.5*r).round(8)) & (y.mae.round(8)<= (.75*r).round(8)) & (y.giveback.round(8)<=r)
    else:
        eligible = (y.net.round(8)>0) & (y.mae.round(8)<=(1.5*r).round(8)) & (y.giveback.round(8)<=(2*r).round(8))
    known = y.status.ne(2)
    check(col+"_known",y.loc[known,col].eq((eligible & y.status.eq(1))[known]).fillna(False))
    check(col+"_censored",y.loc[~known,col].isna())


def _order(origin, ent):
    w = origin.upper-origin.lower
    sign = int(ent.side)
    edge = origin.lower if sign==1 else origin.upper
    def snap(v):
        return round(np.rint(v/.10)*.10,8)
    stop = snap(edge-sign*.10*w)
    stop = min(stop,snap(edge)-.10) if sign==1 else max(stop,snap(edge)+.10)
    confirm = 0. if ent.entry_mode=="touch" else max(.10,snap(.12*w))
    return Order(sign,snap(edge+sign*.15*w),confirm,snap(edge+sign*.5*w),round(stop,8),max(.5,.25*w))


def verify_corpus(folder, scope="all", per_stratum=2):
    folder = Path(folder)
    cfg = json.loads((folder/"config.json").read_text())
    protocol = json.loads((folder/"protocol.json").read_text())
    if cfg["end_exclusive"] > "2026-05-01":
        raise ValueError("Development dates must predate May")
    sources = _sources(cfg)
    check = Checks()
    check("coverage_dates",sorted(protocol["dates"])==sorted(sources.keys()))
    dates = [dt for dt in sorted(sources) if scope=="all" or dt<cfg["selection_start"]]
    if scope=="pilot":
        dates = dates[:3]
    if scope=="all" and not (folder/"learning"/"freeze.json").exists():
        raise ValueError("Freeze held-out choices before opening March/April outcomes")
    menu = pd.read_parquet(folder/"policies.parquet").set_index("policy_id",verify_integrity=True)
    rng = np.random.default_rng(56137)
    samples = {}
    status_counts = Counter()
    for date in dates:
        day_dir = folder/"days"/date
        rec = json.loads((day_dir/"receipt.json").read_text())
        cap = sources[date]
        source = ROOT/cap["market"]/"quotes.parquet"
        features = ROOT/cap["features"]/"features.parquet"
        check("native_bytes",_sha(source)==rec["source_sha256"]==cap["market_payloads"]["quotes.parquet"])
        check("feature_bytes",_sha(features)==rec["feature_sha256"]==cap["feature_sha256"])
        for name, digest in rec["tables_sha256"].items():
            check("day_artifact_bytes",_sha(day_dir/name)==digest)
        o = pd.read_parquet(day_dir/"origins.parquet").set_index("origin_id",verify_integrity=True)
        check("all_exogenous_grid", np.array_equal(o.index.to_numpy(),np.arange(
            pd.Timestamp(date+" "+cfg["grid_start"],tz="UTC").value//NS,
            pd.Timestamp(date+" "+cfg["grid_end"],tz="UTC").value//NS+1,cfg["stride_s"])))
        check("origin_availability",o.loc[o.eligible,"decision_ns"]>=int(cap["entry"]["selection"]["selection_available_ns"]))
        if not o.eligible.any():
            check("unadmitted_day",rec["outcomes"]==0 and rec["entries"]==0)
            continue
        en = pd.read_parquet(day_dir/"entries.parquet").set_index("entry_id",verify_integrity=True)
        y = pd.read_parquet(day_dir/"outcomes.parquet")
        check("entry_slots",np.array_equal(np.sort(en.index),np.sort((4*o.index[o.eligible].to_numpy()[:,None]+np.arange(4)).ravel())))
        check("matched_entries",len(y)==len(en)*len(menu) and not y.duplicated(["entry_id","policy_id"]).any())
        check("policy_ids",y.policy_id.isin(menu.index))
        q = y.merge(en.drop(columns=["date","split","prior_nine_date"]),left_on="entry_id",right_index=True,
                    how="left",validate="many_to_one",suffixes=("","_entry"))
        check("shared_fill_origin",q.origin_id==q.origin_id_entry)
        check("shared_fill_time",q.entry_offset_ns==q.entry_offset_ns_entry)
        check("shared_fill_price",np.isclose(q.entry_price,q.entry_price_entry,atol=1e-7,rtol=0,equal_nan=True))
        check("shared_risk",np.isclose(q.risk_unit,q.risk_unit_entry,atol=1e-7,rtol=0))
        done = q.status.eq(1)
        status_counts.update(q.status.value_counts().to_dict())
        check("known_hold",q.loc[done,"hold_s"].between(0,540))
        check("cash", np.isclose((q.side*(q.exit_price-q.entry_price)-cfg["fee"])[done],
                                 q.loc[done,"net"],atol=1e-7,rtol=0))
        active = q.activated.eq(1) & done
        check("activation_order",q.loc[active,"activation_offset_ns"].between(q.loc[active,"entry_offset_ns"],q.loc[active,"exit_offset_ns"]))
        check("activation_stop_improved",(q.side*(q.stop_at_exit-q.stop_level))[active]>0)
        check("uncensored_inactive_stop",(q.loc[done&~active,"stop_at_exit"]-q.loc[done&~active,"stop_level"]).abs()<1e-7)
        check("strict_subset",~q.strict_ok.fillna(False) | q.favorable_ok.fillna(False))
        for grade in ("strict_ok","favorable_ok"):
            _grade(check,q,grade)
        # Protect against accidentally certifying unchanged baseline rows only.
        # Cover each stopping policy, side and activation; rare reasons add
        # additional witnesses. Sampling is independent of net payoff.
        q["rank_random"] = rng.random(len(q))
        q["sample_activation"] = q.activated.fillna(0).astype(bool)
        for groups in (["policy_id","side","sample_activation"],["side","reason"]):
            for group,sub in q.groupby(groups,sort=False):
                key=(tuple(groups),group)
                candidates=sub.nsmallest(per_stratum,"rank_random")
                if key in samples:
                    candidates=pd.concat([candidates,samples[key]]).nsmallest(per_stratum,"rank_random")
                samples[key]=candidates
    candidates = pd.concat(samples.values()).drop_duplicates(["entry_id","policy_id"])
    calendar = MarketCalendar()
    for date, day in candidates.groupby("date"):
        origins = pd.read_parquet(folder/"days"/date/"origins.parquet").set_index("origin_id")
        cap = sources[date]
        market = ROOT/cap["market"]/"quotes.parquet"
        features = ROOT/cap["features"]/"features.parquet"
        for origin_id, group in day.groupby("origin_id"):
            o = origins.loc[origin_id]
            clock = int(o.decision_ns)
            raw = _native(market,clock,calendar,int(o.scale_s),666)
            if raw is None:
                raise AssertionError(f"Missing native support {date}, {origin_id}")
            _prefix_checks(check,o,raw[:3])
            check("native_features_admitted",_admission(features,clock,raw[3]))
            for row in group.itertuples(index=False):
                z = menu.loc[row.policy_id]
                variant = Stop(*(getattr(z,k) for k in Stop.__dataclass_fields__))
                order = _order(o,row)
                check("entry_levels",np.isclose([order.trigger,order.confirmation,order.stop,order.target,order.risk],
                      [row.entry_level,row.confirm_distance,row.stop_level,row.target_level,row.risk_unit],atol=1e-7,rtol=0))
                expected = replay(raw[:3],clock,order,variant)
                for col,value in expected.items():
                    actual = getattr(row,col)
                    if col=="status":
                        actual = STATUS[int(actual)]
                    if col=="reason":
                        if row.status==2:
                            continue
                        actual = EXIT_REASONS[int(actual)]
                    ok = actual==value if col in ("status","reason") or col.endswith("_ns") else np.isclose(actual,value,rtol=0,atol=1e-7)
                    check("native_"+col,ok,dict(entry=int(row.entry_id),policy=int(row.policy_id),col=col,saved=str(actual),reference=str(value)))
    return {**check.record(),"scope":scope,"days":len(dates), "native_cases":len(candidates), "status_counts":dict(status_counts)}


def verify_learning(folder,revision="learning"):
    """Use the actual frozen estimator with reloaded causal X, and poison every
    outcome-like column. Only after parity, compare the saved ledger with raw
    realized outcome rows on its exact action keys.
    """
    import joblib
    from . import learn
    if revision=="learning_v2":
        from .learn_v2 import predict_choices
    else:
        predict_choices=learn.predict_choices
    folder = Path(folder)
    out = folder/revision
    freeze = json.loads((out/"freeze.json").read_text())
    setup = json.loads((folder/"protocol.json").read_text())
    if any(d>="2026-05-01" for d in setup["dates"]):
        raise ValueError("Out-of-scope source date")
    dates = [d for d in setup["dates"] if d >= "2026-03-01"]
    check = Checks()
    check("before_evaluation", [max(freeze["train_dates"]) < "2026-02-01",
          min(freeze["selection_dates"]) >= "2026-02-01", max(freeze["selection_dates"]) < min(dates)])
    check("tested_dates",sorted(freeze["evaluation_dates"])==dates)
    check("frozen_hashes",[_sha(out/"model.joblib")==freeze["model_sha256"],
          _sha(out/"decisions.parquet")==freeze["decisions_sha256"]])
    # Independent feature allowlist. In particular, decision inputs must never
    # depend on time to exit, standing gains after entry or later eligibility.
    allowed = {"width","spread","risk_unit","side","return_trigger","relative_position","delay_s",
               "target_left_R","stop_left_R","hour_sin","hour_cos","iterations","half_crossings",
               "center_crossings","low_visits","high_visits","low_visit_age_s","high_visit_age_s",
               "low_shift_frac","high_shift_frac","width_change_frac","center_shift_frac",
               "outside_fraction","path_efficiency"}
    bundle=joblib.load(out/"model.joblib")
    for family, (_,columns,_) in bundle["models"].items():
        check("safe_features",set(columns)<=allowed and columns==freeze["selected_family_features"][family])
    from unittest.mock import patch
    read_table=pd.read_parquet
    opened=[]
    def restrict_inputs(path,*args,**kwargs):
        path=Path(path)
        if path.name not in ("entries.parquet","origins.parquet") or path.parent.name not in dates:
            raise ValueError(f"Held-out inference opened undeclared data: {path}")
        opened.append(str(path))
        return read_table(path,*args,**kwargs)
    with patch.object(pd,"read_parquet",side_effect=restrict_inputs):
        x=learn.get_entries(folder,dates)
        predicted, _ = predict_choices(bundle,x)
        poison=x.copy()
        random=np.random.default_rng(1138)
        for col in ("exit_ns","exit_offset_ns","hold_s","mae","mfe","net","giveback","future_net",
                    "strict_ok","favorable_ok","activated","activation_offset_ns","stop_at_exit",
                    "stop_updates","exit_price","reason","status","entry_reason"):
            poison[col]=random.normal(size=len(x))
        adversarial,_=predict_choices(bundle,poison.sample(frac=1,random_state=730))
        repeated,_=predict_choices(bundle,x)
    saved=read_table(out/"decisions.parquet")
    keys=["entry_id","role"]
    def indexed(frame):
        return frame.set_index(keys,verify_integrity=True).sort_index()
    s,p,alt = map(indexed,(saved,predicted,adversarial))
    check("reproduce_frozen",s.index.equals(p.index) and s.equals(p))
    check("repeatability",s.equals(indexed(repeated)))
    check("future_and_order_invariance",s.index.equals(alt.index) and s.equals(alt))
    check("no_y_reads", len(opened)>0 and all(Path(f).name != "outcomes.parquet" for f in opened))
    check("one_sequential_arm",saved[saved.sequential].groupby(["origin_id","role"]).size().eq(1))
    nearest=saved.merge(x[["entry_id","position_frac"]],on="entry_id",validate="many_to_one")
    expected_mask = nearest.entry_mode.eq("return") & nearest.side.eq(np.where(nearest.position_frac<=.5,1,-1))
    check("sequential_chosen_at_origin",nearest.sequential==expected_mask)
    if (out/"ledger.parquet").exists():
        ledger=read_table(out/"ledger.parquet")
        check("ledger_full",indexed(ledger)[s.columns].equals(s))
        y=learn.read_outcomes(folder,dates)
        realized=ledger.merge(y[["entry_id","policy_id","status","net"]],on=["entry_id","policy_id"],
                              validate="many_to_one",suffixes=("","_truth"))
        check("label_single_join",len(realized)==len(ledger))
        check("realized_status",realized.status==realized.status_truth)
        check("realized_payoff",np.isclose(realized.net,realized.net_truth,atol=1e-8,rtol=0,equal_nan=True))
    else:
        raise ValueError("Ledger not yet finalized")
    return {**check.record(), "frozen_roles":sorted(saved.role.unique()),"heldout_days":len(dates)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--scope", choices=("all","train","pilot","learning","learning_v2"), default="all")
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report=verify_learning(args.root,args.scope) if args.scope.startswith("learning") else verify_corpus(args.root,args.scope)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.write:
        (args.root/("native_audit_"+args.scope+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    raise SystemExit(report["status"]!="PASS")
