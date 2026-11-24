"""Frozen first-profit policy evaluation with disjoint feature/label reads.

Use prepare -> seal -> score, in separate invocations. This supersedes the
evaluation-only entry point in profit_search. The search code and model
selection score are left intact. No evaluation outcomes are used to fit
weights or select the treatment, margin, baseline, or clock phase.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import profit_search as search
from .build import write_json
from .verify import _sha


KEYS = ["date","origin_ns","scale_s","target_frac","side"]
META = KEYS + ["gate_ns","risk","relative_position"]
ROLES = ["hard","fixed","best_development","selected"]


def _safe_dates(study):
    proto = json.loads((study/"protocol.json").read_text())
    dates = proto["dates"]
    if dates!=sorted(set(dates)) or dates[0]<"2025-10-01" or dates[-1]>="2026-05-01":
        raise ValueError("Expected strictly chronological development dates before May")
    complete = json.loads((study/"complete.json").read_text())
    if set(complete) != set(dates):
        raise ValueError("Incomplete daily corpus")
    return proto,dates


def _attach_meta(df):
    frame=df.copy()
    frame["organizer"] = (frame.relative_position.le(.5) &
        ~(frame.relative_position.eq(.5)&frame.side.eq(-1)) &
        frame.scale_s.eq(360)&frame.target_frac.eq(.85))
    frame["phase"]=((frame.origin_ns//10**9-(8*3600+15*60))//120)%6
    return frame


def _block(study,dates,columns,gates_only):
    # Some all-ineligible runs contain parquet with no columns; schema
    # inspection is metadata only and does not read any outcome payload.
    frames=[]
    for day in dates:
        file=pq.ParquetFile(study/"days"/(day+".parquet"))
        if file.metadata.num_rows==0:
            continue
        available=set(file.schema_arrow.names)
        absent=set(columns)-available
        if set(KEYS+["gate_ns"])-available:
            raise ValueError("Missing economic identity columns on "+day)
        part=file.read(columns=[c for c in columns if c in available]).to_pandas()
        if not part.date.eq(day).all():
            raise ValueError("Date/partition mismatch")
        if absent and part.gate_ns.ge(0).any():
            raise ValueError("Missing columns in gated population: "+str(absent))
        for col in absent:
            part[col]=np.nan
        if gates_only:
            part=part[part.gate_ns.ge(0)]
        frames.append(part)
    if not frames:
        raise ValueError("No usable corpus rows")
    frame=pd.concat(frames,ignore_index=True)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicated population key")
    return frame


def _read_x(study,dates,spec):
    columns=list(dict.fromkeys(META+search.FEATURES[spec["features"]]))
    # The declared features are known by the first observed gate. The only
    # non-causal quantities allowed anywhere in this module are in _read_y.
    admissible=set(META+search.GEOM+search.LIVE+search.PATH+search.BOOK)
    if not set(columns)<=admissible or any(c.startswith(("net_","dd_","mae_","reason_","hold_")) for c in columns):
        raise ValueError("Unrecognised input")
    x=_block(study,dates,columns,True)
    if not x.gate_ns.ge(x.origin_ns).all():
        raise ValueError("Gate earlier than plan")
    return _attach_meta(x),columns


def _read_y(study,dates):
    columns=KEYS+["gate_ns","relative_position","status","fill_offset"] + [
        prefix+"_"+name for name in search.ARMS for prefix in ("net","dd","mae")]
    return _attach_meta(_block(study,dates,columns,False))


def _pred(model, x, spec):
    if spec["family"]=="extra":
        model.n_jobs=1
        return search.scores(model,x,spec)
    # CatBoost's trained model is not mutated; the read-only predictor is
    # routed through the exact utility conversion from the frozen search.
    class SerialPrediction:
        def predict(self,features):
            return model.predict(features,thread_count=1)
    return search.scores(SerialPrediction(),x,spec)


def _roles(model,x,policy,fixed):
    scores=_pred(model,x,policy["spec"])
    choice=search.selected(scores,policy["margin"])
    hard=np.zeros(len(x),dtype=int)
    return dict(hard=hard,fixed=np.full(len(x),fixed,dtype=int),
                best_development=choice,selected=choice if policy["deploy_adaptive"] else hard)


def prepare(study,search_dir,out):
    if out.exists():
        raise FileExistsError(out)
    upstream,dates=_safe_dates(study)
    search_protocol=json.loads((search_dir/"protocol.json").read_text())
    if (_sha(Path(search.__file__))!=search_protocol["code"] or
        _sha(study/"complete.json")!=search_protocol["data"]):
        raise ValueError("Mismatch with upstream search")
    policy=json.loads((search_dir/"freeze.json").read_text())
    if policy["rank_sha256"]!=_sha(search_dir/"development_ranking.csv"):
        raise ValueError("Frozen search ranking changed")
    past=[d for d in dates if d<"2026-03-01"]
    future=[d for d in dates if d>="2026-03-01"]
    # Exactly the original label population/weights, using only pre-March.
    train=search.load(study,eval_days=False)
    if not set(train.date)<=set(past) or max(past)>=min(future):
        raise ValueError("Nonchronological fit")
    out.mkdir(parents=True,exist_ok=False)
    model=search.fit(train,policy["spec"])
    if policy["spec"]["family"]=="extra":
        model.n_jobs=1
    joblib.dump(model,out/"model.joblib",compress=2)
    net,_,_=search.arrays(train)
    complete=np.isfinite(net).all(axis=1)
    if not complete.any():
        raise ValueError("No paired completed training cases")
    # Same fixed comparison as the original evaluation. Training examples
    # have one vote here, while the fitted adaptive model balances dates.
    fixed=int(np.argmax(np.mean(net[complete],axis=0)))
    dry_rows=train.sample(n=min(128,len(train)),random_state=417)
    before=_roles(model,dry_rows,policy,fixed)
    after=_roles(joblib.load(out/"model.joblib"),dry_rows,policy,fixed)
    if any(not np.array_equal(before[k],after[k]) for k in ROLES):
        raise ValueError("Model serialization changed predictions")
    receipt={"phase":"PREPARED","prepared_utc":datetime.now(timezone.utc).isoformat(),
             "search_freeze_sha":_sha(search_dir/"freeze.json"),"search_protocol_sha":_sha(search_dir/"protocol.json"),
             "search_source_sha":search_protocol["code"],"evaluator_sha":_sha(Path(__file__)),
             "data_manifest_sha":_sha(study/"complete.json"),"protocol_sha":_sha(study/"protocol.json"),
             "model_sha":_sha(out/"model.joblib"),"policy":policy,"fixed":fixed,"train_dates":past,
             "evaluation_dates":future, "n_train_gates":len(train), "n_known_all_training_net":int(complete.sum()),
             "test_columns":list(dict.fromkeys(META+search.FEATURES[policy["spec"]["features"]])),
             "phase_count":6}
    write_json(out/"prepared.json",receipt)
    return receipt


def _prepared(study,out):
    r=json.loads((out/"prepared.json").read_text())
    if (r["model_sha"]!=_sha(out/"model.joblib") or r["evaluator_sha"]!=_sha(Path(__file__))
        or r["data_manifest_sha"]!=_sha(study/"complete.json") or r["protocol_sha"]!=_sha(study/"protocol.json")
        or r["search_source_sha"]!=_sha(Path(search.__file__))):
        raise ValueError("Prepared artifacts changed")
    return r


def seal(study,out):
    if (out/"seal.json").exists() or (out/"evaluation_decisions.parquet").exists():
        raise FileExistsError("Choices already sealed")
    r=_prepared(study,out)
    x,fields=_read_x(study,r["evaluation_dates"],r["policy"]["spec"])
    if fields!=r["test_columns"]:
        raise ValueError("Feature projection differs from prepared manifest")
    choices=x[KEYS+["gate_ns","organizer","phase"]].copy()
    model=joblib.load(out/"model.joblib")
    for role,vec in _roles(model,x,r["policy"],r["fixed"]).items():
        choices[role]=vec
    shuffled=x.sample(frac=1.,random_state=983)
    check=shuffled[KEYS].copy()
    for role,vec in _roles(model,shuffled,r["policy"],r["fixed"]).items():
        check[role]=vec
    pd.testing.assert_frame_equal(choices.set_index(KEYS)[ROLES].sort_index(),check.set_index(KEYS)[ROLES].sort_index())
    choices.to_parquet(out/"evaluation_decisions.parquet",index=False)
    seal_info={"phase":"SEALED","sealed_utc":datetime.now(timezone.utc).isoformat(),
               "prepared_sha":_sha(out/"prepared.json"),"choice_sha":_sha(out/"evaluation_decisions.parquet"),
               "rows":len(choices),"projected_columns":fields}
    write_json(out/"seal.json",seal_info)
    return seal_info


def score(study,out):
    if (out/"evaluation_ledger.parquet").exists():
        raise FileExistsError("Already scored")
    r=_prepared(study,out)
    seal_info=json.loads((out/"seal.json").read_text())
    decisions=pd.read_parquet(out/"evaluation_decisions.parquet")
    if (seal_info["prepared_sha"]!=_sha(out/"prepared.json") or
        seal_info["choice_sha"]!=_sha(out/"evaluation_decisions.parquet") or seal_info["rows"]!=len(decisions)):
        raise ValueError("Choice seal mismatch")
    fingerprints=json.loads((study/"complete.json").read_text())
    for day in r["evaluation_dates"]:
        if _sha(study/"days"/(day+".parquet"))!=fingerprints[day]:
            raise ValueError("Evaluation payload changed for "+day)
    full=_read_y(study,r["evaluation_dates"])
    reached=full.loc[full.gate_ns.ge(0)].reset_index(drop=True)
    identities=KEYS+["gate_ns","organizer","phase"]
    pd.testing.assert_frame_equal(decisions[identities],reached[identities])
    joined=decisions.merge(reached,on=identities,how="inner",sort=False,validate="one_to_one")
    pd.testing.assert_frame_equal(joined[identities],decisions[identities])
    ledger=decisions.copy()
    daily=[]
    for role in ROLES:
        arm=joined[role].to_numpy(dtype=int)
        daily.append(search.daily(joined,arm).assign(role=role))
        for metric in ("net","dd","mae"):
            array=joined[[metric+"_"+a for a in search.ARMS]].to_numpy(dtype=float)
            ledger[metric+"_"+role]=array[np.arange(len(joined)),arm]
    ledger.to_parquet(out/"evaluation_ledger.parquet",index=False)
    pd.concat(daily,ignore_index=True).to_csv(out/"evaluation_days.csv",index=False)
    # Each phase is a different non-overlapping account; never combine phase
    # totals into one simulated portfolio. Non-gate fills are managed by hard.
    organizer=full[full.organizer].copy()
    all_slots=[]
    for day in r["evaluation_dates"]:
        first=pd.Timestamp(day+" 08:15",tz="UTC").value
        for i in range(361):
            all_slots.append((day,first+i*120*10**9,i%6))
    slots=pd.DataFrame(all_slots,columns=["date","origin_ns","phase"])
    slot_keys=["date","origin_ns","phase"]
    accounts=slots.merge(organizer[slot_keys+["gate_ns","status","net_hard","fill_offset"]],
        on=slot_keys,how="left",validate="one_to_one")
    active=ledger[ledger.organizer]
    accounts=accounts.merge(active[slot_keys+[m for role in ROLES for m in (role,"net_"+role)]],
        on=slot_keys,how="left",validate="one_to_one",suffixes=("_base","_chosen"))
    # Missing eligible proposal and observed no-entry yield zero. Censored
    # baseline/treatment exposure remains NaN and is reported separately.
    gated=accounts.gate_ns.ge(0)
    baseline=accounts.net_hard_base.where(accounts.status.eq(1),0.).mask(accounts.status.eq(2))
    account_rows=[]
    for role in ROLES:
        col="net_hard_chosen" if role=="hard" else "net_"+role
        pnl=baseline.where(~gated,accounts[col])
        for (day,phase),idx in accounts.groupby(["date","phase"]).indices.items():
            pay=pnl.iloc[idx]
            b=baseline.iloc[idx]
            common=pay.notna()&b.notna()
            account_rows.append((day,phase,role,len(idx),int(gated.iloc[idx].sum()),int(pay.isna().sum()),
                                 float(pay.sum()),int(common.sum()),float((pay[common]-b[common]).sum())))
    report=pd.DataFrame(account_rows,columns=["date","phase","role","slots","reached","unknown","known_pnl","paired_known","paired_delta"])
    report.to_csv(out/"account_days_by_phase.csv",index=False)
    written=["evaluation_ledger.parquet","evaluation_days.csv","account_days_by_phase.csv"]
    stamp={"phase":"SCORED","scored_utc":datetime.now(timezone.utc).isoformat(),
           "seal_sha":_sha(out/"seal.json"),"hashes":{n:_sha(out/n) for n in written},
           "gates":len(joined),"individual_phase_accounts":6}
    write_json(out/"score_receipt.json",stamp)
    return stamp


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","seal","score"])
    parser.add_argument("study",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--search",type=Path)
    args=parser.parse_args()
    if args.stage=="prepare":
        if args.search is None:
            parser.error("prepare needs --search")
        result=prepare(args.study,args.search,args.out)
    else:
        result=(seal if args.stage=="seal" else score)(args.study,args.out)
    print(result["phase"],flush=True)
