"""Fit only pre-boundary data, persist and hash inference choices, then open paired outcomes once.

Four stages are restartable. A development rehearsal can use the same entry points with a
February boundary and a different folder, exercising seals and replay without opening final Y.
"""
import argparse
import hashlib
import json
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_hurdle as H
from . import profit_sequence_binary as B
from . import profit_sequence_controls as C
from . import profit_sequence_select as S
from . import profit_sequence_portfolio as PF
from . import profit_sequence_transfer as U
from . import profit_sequence_strata as G
from . import profit_sequence_feasibility as E
from . import profit_sequence_risk_prefix as RG
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd


def dates_and_knobs(args):
    ds=json.loads((SOURCE/"protocol.json").read_text())["dates"]
    if args.rehearse:
        cut="2026-02-01"
        final=[d for d in ds if d>=cut and d<"2026-03-01"][:3]
    else:
        cut="2026-03-01"
        final=[d for d in ds if cut<=d<"2026-05-01"]
    prior=[d for d in ds if d<cut]
    if not prior or not final:
        raise ValueError("Empty calendar partition")
    return prior,final


def fixed_from_all(meta,raw,known):
    ix=np.flatnonzero(known)
    w=T.session_weights(meta.iloc[ix].date.to_numpy())
    return int(np.average(raw[ix,:,0]-raw[ix,0:1,0],weights=w,axis=0).argmax())


def freeze(args):
    out=args.output
    src=args.selection/"model_selection.json"
    selection=json.loads(src.read_text())
    transfer=args.selection.parent/"transfer_selection"/"portfolio_selection.json"
    if not args.rehearse and not transfer.is_file():
        raise ValueError("Generate the registered pre-March fixed-schedule selection before final inference")
    transfer_digest=sha256(transfer) if transfer.is_file() and not args.rehearse else None
    if transfer.is_file() and not args.rehearse:
        run=json.loads(transfer.read_text())
        selection["roles"]["portfolio"]=run["candidate"]
        if run["spec"]:
            selection["selected_configs"]["portfolio"]=run["spec"]
    ids=selection["roles"]
    prior,eval_dates=dates_and_knobs(args)
    if (out/"freeze.json").exists():
        f=load_seal(out)
        if f["model_selection_sha"]!=sha256(src) or f["evaluation_dates"]!=eval_dates or f.get("portfolio_selection_sha")!=transfer_digest:
            raise ValueError("Different frozen model selection or dates")
        return f
    out.mkdir(parents=True,exist_ok=True)
    meta,seq=M.read_x(prior,args.root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    # Scale and model fitting consume earlier sessions; reserve 12 latest complete development dates.
    boundary=prior[-12]
    fit=np.flatnonzero((meta.date<boundary).to_numpy()&known)
    inner=np.flatnonzero((meta.date>=boundary).to_numpy()&known)
    # Evaluation branch accepts sequence tapes/metadata only; it has no path to raw outcome columns.
    ev,xev=M.read_x(eval_dates,args.root)
    evrows=np.arange(len(ev))
    dec=ev[KEY+["gate_ns"]].copy()
    grade_inputs=RG.extract(args.root,eval_dates)
    if not grade_inputs[KEY+["gate_ns"]].equals(dec):raise ValueError("Causal grade-prefix key mismatch")
    grade_cols=KEY+["gate_ns","prior_mae_r","prior_giveback_r","strict_still_possible","favorable_still_possible"]
    grade_inputs[grade_cols].to_parquet(out/"gate_prior_risk.parquet",index=False)
    feasible=None
    if "expert" in ids:
        geom=E.inputs(ev)
        geom.to_parquet(out/"gate_geometry.parquet",index=False)
        feasible,_=E.masks(geom)
    fixed=fixed_from_all(meta,raw,known)
    probs={}
    models=[]
    roles={}
    for role,ident in ids.items():
        if role in selection["selected_configs"]:
            s=selection["selected_configs"][role]
            key_conf=[]
            ps=[]
            for cfg in s["configs"]:
                cfg=dict(cfg)
                if args.rehearse:
                    cfg["epochs"]=2
                key=s["kind"]+"-"+M.signature(cfg)
                if key not in probs:
                    folder=out/"models"/key
                    if s["kind"]=="direct":
                        model,scale=T.fit(meta,seq,y,fit,inner,cfg,folder,args.device)
                        pred=T.predict(ev,xev,evrows,cfg,model,scale,args.device)
                    elif s["kind"]=="hurdle":
                        bundle=H.fit_hurdle(meta,H.warped_paths(seq,cfg["clock"]),y,fit,inner,cfg,folder,args.device)
                        pred,_=H.predict(ev,H.warped_paths(xev,cfg["clock"]),evrows,cfg,bundle,args.device)
                    elif s["kind"]=="binary":
                        si,ti=(U.fit_masks(meta,fit,inner,cfg["population"]) if "population" in cfg else (fit,inner))
                        bundle=B.binary_fit(meta,seq,y,si,ti,cfg,folder,args.device)
                        pred,_=B.predict(ev,xev,evrows,cfg,bundle,args.device)
                    else:
                        raise ValueError(s["kind"])
                    probs[key]=pred
                    scaler_name={"direct":"scale.npz","hurdle":"sca.npz","binary":"scales.npz"}[s["kind"]]
                    models.append(dict(candidate=key,kind=s["kind"],cfg=cfg,model_sha=sha256(folder/"model.pt"),fit_sha=sha256(folder/"fit.json"),
                        scaler=scaler_name,scaler_sha=sha256(folder/scaler_name)))
                ps.append(probs[key])
                key_conf.append(key)
            if role=="expert":
                arms=S.majority([E.choose(p,ev.risk.to_numpy(),s["rule"],feasible) for p in ps])
            else:
                arms=S.majority([M.pick(p,ev.risk.to_numpy(),s["rule"]) for p in ps])
            navg=np.mean(ps,axis=0)[evrows,arms]
            for j,name in enumerate(M.REGRESSION+M.EVENTS):
                dec["pred_"+role+"_"+name]=navg[:,j]
            for k,j in [("strict",4),("favorable",5)]:
                dec["pred_"+role+"_"+k+"_budgeted"]=np.where(grade_inputs[k+"_still_possible"],navg[:,j],0.)
            roles[role]=dict(candidate=ident,models=key_conf,rule=s["rule"],mechanical_feasibility=(role=="expert"),
                seed_aggregation="most votes; smallest ordinal on numerical tie")
        elif ident in ("HARD","TIGHT","FIXED_TRAIN"):
            arm={"HARD":0,"TIGHT":ORDERS.index("tight"),"FIXED_TRAIN":fixed}[ident]
            arms=np.full(len(ev),arm,dtype=int)
            roles[role]=dict(candidate=ident,constant=arm)
        else:
            raise ValueError("No configuration for "+ident)
        dec["arm_"+role]=arms.astype("int8")
    path=out/"gated_decisions.parquet"
    dec.to_parquet(path,index=False)
    code=[Path(__file__),Path(M.__file__),Path(T.__file__),Path(H.__file__),Path(B.__file__),Path(C.__file__),Path(PF.__file__),Path(U.__file__),Path(S.__file__),Path(G.__file__),Path(E.__file__),Path(RG.__file__)]
    inventory=[dict(date=v,receipt_sha=sha256(args.root/"tapes"/v/"receipt.json")) for v in prior+eval_dates]
    save_json(out/"data_inventory.json",inventory)
    f=dict(status="DECISIONS_WRITTEN_WITHOUT_FINAL_OUTCOMES",at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        screening="rehearsal" if args.rehearse else "March-April development final",
        training_dates=prior,fit_dates=sorted(meta.iloc[fit].date.unique()),inner_dates=sorted(meta.iloc[inner].date.unique()),
        evaluation_dates=eval_dates,gate_rows=len(ev),fit_rows=len(fit),inner_rows=len(inner),fixed_train_arm=fixed,
        roles=roles,models=models,decisions_sha=sha256(path),model_selection_sha=sha256(src),
        code_sha={p.name:sha256(p) for p in code},policy_protocol_sha=sha256(T.PROTOCOL),
        coordinates=["native BBO as of exact sampled times","published known flow in the same epoch"],
        static_feature_allowlist=M.STATIC,arm_order=ORDERS,source_protocol_sha=sha256(SOURCE/"protocol.json"),
        data_inventory_sha=sha256(out/"data_inventory.json"),device=args.device,
        binary_protocol_sha=sha256(Path(__file__).with_name("profit_sequence_binary_protocol.json")),
        geometry_sha=sha256(out/"gate_geometry.parquet") if feasible is not None else None,
        prior_risk_sha=sha256(out/"gate_prior_risk.parquet"),
        prior_grade_protocol_sha=sha256(Path(__file__).with_name("profit_sequence_grade_protocol.json")),
        expert_protocol_sha=sha256(Path(__file__).with_name("profit_sequence_feasibility_protocol.json")),
        portfolio_selection_sha=transfer_digest)
    save_json(out/"freeze.json",f)
    print("SEALED",f["at_utc"],len(dec),f["decisions_sha"],flush=True)
    return f


def load_seal(out):
    f=json.loads((out/"freeze.json").read_text())
    if sha256(out/"gated_decisions.parquet")!=f["decisions_sha"]:
        raise ValueError("Frozen decisions modified")
    if max(f["training_dates"])>=min(f["evaluation_dates"]) or max(f["fit_dates"])>=min(f["inner_dates"]):
        raise ValueError("Overlapping fit, early-stop or final dates")
    if "data_inventory_sha" in f and sha256(out/"data_inventory.json")!=f["data_inventory_sha"]:
        raise ValueError("Input inventory modified")
    if f.get("geometry_sha") and sha256(out/"gate_geometry.parquet")!=f["geometry_sha"]:
        raise ValueError("Frozen gate geometry modified")
    if f.get("prior_risk_sha") and sha256(out/"gate_prior_risk.parquet")!=f["prior_risk_sha"]:
        raise ValueError("Frozen prior risk changed")
    for model in f["models"]:
        folder=out/"models"/model["candidate"]
        if sha256(folder/"model.pt")!=model["model_sha"]:
            raise ValueError("Model modified")
        if sha256(folder/"fit.json")!=model["fit_sha"]:
            raise ValueError("Fitting identity modified")
        if "scaler_sha" in model and sha256(folder/model["scaler"])!=model["scaler_sha"]:
            raise ValueError("Fitted scaler modified")
    return f


def obtain(out):
    f=load_seal(out)
    if (out/"labels_opened.json").exists():
        lab=json.loads((out/"labels_opened.json").read_text())
        if sha256(out/"paired_outcomes.npy")!=lab["outcome_sha"] or lab["freeze_sha"]!=sha256(out/"freeze.json"):
            raise ValueError("Outcome cache altered or belongs to different sealed run")
        return f
    # Record freeze before the first read of any actual evaluation Y.
    path=out/"outcome_open_started.json"
    if not path.exists():
        save_json(path,dict(at_utc=pd.Timestamp.now(tz="UTC").isoformat(),freeze_sha=sha256(out/"freeze.json")))
    dec=pd.read_parquet(out/"gated_decisions.parquet",columns=KEY)
    raw=M.read_raw(dec)
    tmp=out/"outcomes.part"
    with tmp.open("wb") as fh:
        np.save(fh,raw,allow_pickle=False)
    tmp.replace(out/"paired_outcomes.npy")
    save_json(out/"labels_opened.json",dict(freeze_sha=sha256(out/"freeze.json"),outcome_sha=sha256(out/"paired_outcomes.npy"),
        completed=pd.Timestamp.now(tz="UTC").isoformat(),rows=len(raw),all_arms_complete=int(np.isfinite(raw).all(axis=(1,2)).sum())))
    return f


def lower_tail(values):
    values=np.asarray(values,dtype=float)
    n=max(1,int(np.ceil(.05*len(values))))
    return float(np.partition(values,n-1)[:n].mean()) if len(values) else np.nan


def drawdown_and_streak(net,filled):
    z=np.asarray(net,dtype=float)
    filled=np.asarray(filled,dtype=bool)
    good=np.isfinite(z)
    equity=np.r_[0.,np.cumsum(z[good])]
    dd=float(np.max(np.maximum.accumulate(equity)-equity))
    streak=longest=0
    for value,was_filled in zip(z,filled):
        if not np.isfinite(value):
            streak=0
        elif was_filled:
            streak=streak+1 if value < -1e-6 else 0
            longest=max(longest,streak)
    return dd,longest


def gate_results(args):
    out=args.output
    f=obtain(out)
    d=pd.read_parquet(out/"gated_decisions.parquet")
    meta=pd.concat([pd.read_parquet(args.root/"tapes"/v/"meta.parquet",columns=KEY+["gate_ns"]+G.EXTRA) for v in f["evaluation_dates"]],ignore_index=True)
    if not d[KEY+["gate_ns"]].equals(meta[KEY+["gate_ns"]]):
        raise ValueError("Frozen key mismatches")
    raw=np.load(out/"paired_outcomes.npy")
    truth,known=M.targets(raw,meta.risk.to_numpy())
    grade_inputs=pd.read_parquet(out/"gate_prior_risk.parquet") if f.get("prior_risk_sha") else None
    if grade_inputs is not None:
        if not grade_inputs[KEY+["gate_ns"]].equals(meta[KEY+["gate_ns"]]):raise ValueError("Grade prefix mismatch")
        budget=[]
        for lab,j in [("strict",4),("favorable",5)]:
            possible=grade_inputs[lab+"_still_possible"].to_numpy()
            if (truth[:,:,j].astype(bool)&np.isfinite(raw).all(2)&~possible[:,None]).any():raise ValueError("Contradicted locked risk ceiling")
            event=truth[:,:,j].astype(bool)
            budget.append(dict(grade=lab,gates=len(meta),complete_menu=known.sum(),already_impossible=(~possible).sum(),
                attainable_in_complete=event[known].any(1).sum(),changeable_in_complete=(event[known].any(1)&~event[known].all(1)).sum(),
                grade_available_if_prior_budget=event[known&possible].any(1).mean()))
        pd.DataFrame(budget).to_csv(out/"grade_support.csv",index=False)
    cohorts=("all","prior_nine","remaining")
    previous=json.loads((SOURCE.parent/"development_v1/config.json").read_text())["prior_nine_dates"]
    rows=[]
    pred=[]
    weeks=[]
    cirows=[]
    support=[]
    grades=[]
    for role in f["roles"]:
        arms=d["arm_"+role].to_numpy()
        a=raw[np.arange(len(d)),arms]
        for comp in ["hard","tight","fixed_train"]+(["expert_base"] if role=="expert" else []):
            barm=d["arm_"+comp].to_numpy()
            if role==comp:
                continue
            b=raw[np.arange(len(d)),barm]
            eligible=np.isfinite(a).all(1)&np.isfinite(b).all(1)
            support.extend(C.support_bounds(meta,raw,arms,barm,role+"_vs_"+comp))
            levels=np.arange(len(d))
            for j,gname in [(4,"strict"),(5,"favorable")]:
                chosen=truth[levels,arms,j].astype(bool)
                prior=truth[levels,barm,j].astype(bool)
                for before in [0,1]:
                    for after in [0,1]:
                        subset=eligible&(prior==before)&(chosen==after)
                        grades.append(dict(role=role,comparator=comp,grade=gname,prior_pass=before,selected_pass=after,
                            known_pairs=int(eligible.sum()),changed_actions=int((subset&(arms!=barm)).sum()),rows=int(subset.sum()),
                            net_delta=float((a[subset,0]-b[subset,0]).sum())))
            for name in cohorts:
                cohort=(~meta.date.isin(previous) if name=="remaining" else (meta.date.isin(previous) if name=="prior_nine" else pd.Series(True,index=meta.index))).to_numpy()
                if not cohort.any():
                    continue
                ok=eligible&cohort
                cal=meta.loc[ok,["date"]].copy()
                cal["delta"]=a[ok,0]-b[ok,0]
                cal["net"]=a[ok,0]
                rows.append(dict(role=role,comparator=comp,cohort=name,days=meta.loc[cohort,"date"].nunique(),
                    gates=int(cohort.sum()),nonhard=int((cohort&(arms!=0)).sum()),complete_pairs=int(ok.sum()),
                    unknown_pairs=int((cohort&~eligible).sum()),partial_known=int((ok&~known).sum()),
                    selected_net=float(a[ok,0].sum()),comparator_net=float(b[ok,0].sum()),
                    delta_sum=float(cal.delta.sum()),delta_gate=float(cal.delta.mean()),delta_session_equal=float(cal.groupby("date").delta.mean().mean()),
                    lower5=float(np.quantile(a[ok,0],.05)),comparator_lower5=float(np.quantile(b[ok,0],.05)),
                    expected_shortfall5=lower_tail(a[ok,0]),comparator_expected_shortfall5=lower_tail(b[ok,0])))
                if name=="all":
                    cal["week"]=pd.to_datetime(cal.date).dt.to_period("W").astype(str)
                    summary=cal.groupby("week").agg(days=("date","nunique"),pairs=("delta","size"),net_delta=("delta","sum"),net=("net","sum"))
                    for wk,v in summary.iterrows():
                        weeks.append(dict(role=role,comparator=comp,week=wk,**v.to_dict()))
            if comp in ("hard","tight","expert_base"):
                cirows.extend(C.ci(meta,raw,arms,barm,out/"paired_intervals",role+"_vs_"+comp))
        if "pred_"+role+"_tail_loss_025r" in d:
            for j,target in enumerate(M.REGRESSION+M.EVENTS):
                valid=known
                predicted=d.loc[valid,"pred_"+role+"_"+target].to_numpy()
                real=truth[np.arange(len(d)),arms,j][valid]
                pred.append(dict(role=role,target=target,estimate="raw",rows=int(valid.sum()),predicted_mean=predicted.mean(),actual_mean=real.mean(),
                    mse=np.mean((predicted-real)**2)))
                col="pred_"+role+"_"+target+"_budgeted"
                if col in d:
                    bounded=d.loc[valid,col].to_numpy()
                    prob=np.clip(bounded,1e-7,1-1e-7)
                    priorprob=np.clip(predicted,1e-7,1-1e-7)
                    pred[-1]["logloss"]=float(-(real*np.log(priorprob)+(1-real)*np.log(1-priorprob)).mean())
                    pred.append(dict(role=role,target=target,estimate="causal_budget",rows=int(valid.sum()),predicted_mean=bounded.mean(),
                        actual_mean=real.mean(),mse=np.mean((bounded-real)**2),logloss=float(-(real*np.log(prob)+(1-real)*np.log(1-prob)).mean())))
    pd.DataFrame(rows).to_csv(out/"gate_results.csv",index=False)
    pd.DataFrame(pred).to_csv(out/"gate_calibration.csv",index=False)
    pd.DataFrame(cirows).to_csv(out/"paired_session_intervals.csv",index=False)
    pd.DataFrame(support).to_csv(out/"unknown_scenarios.csv",index=False)
    pd.DataFrame(grades).to_csv(out/"strict_favorable_transitions.csv",index=False)
    pd.DataFrame(weeks).to_csv(out/"weekly_gate_results.csv",index=False)
    G.summarize(meta,raw,d,list(f["roles"])).to_csv(out/"gate_state_strata.csv",index=False)
    for role in [r for r in ["selected","adaptive","binary","portfolio"] if r in f["roles"]]:
        C.placebos(meta,raw,d["arm_"+role].to_numpy(),out/"matched",role,args.replicates)
    save_json(out/"gate_scored.json",dict(freeze_sha=sha256(out/"freeze.json"),outcome_receipt_sha=sha256(out/"labels_opened.json"),rows=len(d)))


def portfolio_results(args):
    out=args.output
    f=obtain(out)
    d=pd.read_parquet(out/"gated_decisions.parquet")
    slots=PF.sequential_inputs(SOURCE,f["evaluation_dates"])
    roles=list(f["roles"])
    ledger=PF.account(slots,d,roles)
    ledger.to_parquet(out/"portfolio.parquet",index=False)
    native_roles=[r for r in ["hard","tight","selected","adaptive","binary","portfolio","expert_base","expert","replicated"] if r in roles]
    PF.independent_check(slots,ledger,native_roles,out)
    daily=[]
    returns=[]
    for frac,group in ledger.groupby("target_frac"):
        base=group[group.role.eq("hard")].set_index(["date","origin_ns"])
        for role,z in group.groupby("role"):
            # Common resampling draws give identical intervals to identical realized return streams.
            rng=np.random.default_rng(2491)
            g=z.set_index(["date","origin_ns"])
            pair=g.net.notna()&base.net.notna()
            acc=pd.DataFrame(dict(delta=(g.net-base.net).where(pair),net=g.net.where(pair),hard=base.net.where(pair),
                slots=1,known=pair,unknown=~pair,gates=g.gate_ns.ge(0),filled=g.fill_offset.ge(0),tightened=g.arm.ne(0)))
            byday=acc.groupby(level="date").sum()
            byday["role"]=role
            byday["frac"]=frac
            daily.append(byday.reset_index())
            boot=byday.delta.to_numpy()[rng.integers(0,len(byday),(4000,len(byday)))].mean(1)
            mb=C.moving_block_means(byday.delta.to_numpy(),rng)
            filled=g.fill_offset.ge(0)
            dd,streak=drawdown_and_streak(g.net.where(pair),filled)
            base_dd,base_streak=drawdown_and_streak(base.net.where(pair),filled)
            returns.append(dict(role=role,frac=frac,days=len(byday),slots=len(g),known_pairs=int(pair.sum()),
                partial_account=bool((~pair).any()),unknown_pairs=int((~pair).sum()),fills=int(byday.filled.sum()),gates=int(byday.gates.sum()),
                active_orders=int(byday.tightened.sum()),selected_known_net=byday.net.sum(),hard_known_net=byday.hard.sum(),
                total_delta=byday.delta.sum(),mean_daily_delta=byday.delta.mean(),ci025=np.quantile(boot,.025),ci975=np.quantile(boot,.975),
                moving_5_session_ci025=np.quantile(mb,.025),moving_5_session_ci975=np.quantile(mb,.975),
                known_only_max_drawdown=dd,hard_known_only_max_drawdown=base_dd,
                proven_losing_streak=streak,hard_proven_losing_streak=base_streak,
                filled_expected_shortfall5=lower_tail(g.net[pair&filled]),hard_filled_expected_shortfall5=lower_tail(base.net[pair&filled])))
    history=pd.concat(daily,ignore_index=True)
    history.to_csv(out/"portfolio_days.csv",index=False)
    previous=json.loads((SOURCE.parent/"development_v1/config.json").read_text())["prior_nine_dates"]
    history["cohort"]=np.where(history.date.isin(previous),"prior_nine","remaining")
    cohorts=history.groupby(["frac","role","cohort"]).agg(sessions=("date","nunique"),slots=("slots","sum"),
        known_pairs=("known","sum"),unknown_pairs=("unknown","sum"),fills=("filled","sum"),gates=("gates","sum"),
        protected=("tightened","sum"),known_net=("net","sum"),hard_known_net=("hard","sum"),total_delta=("delta","sum"),
        mean_daily_delta=("delta","mean"))
    cohorts.to_csv(out/"portfolio_cohorts.csv")
    pd.DataFrame(returns).to_csv(out/"portfolio_results.csv",index=False)
    g=slots[slots.gate_ns.ge(0)][KEY].merge(d[KEY].reset_index(names="idx"),on=KEY,validate="one_to_one")
    raw=np.load(out/"paired_outcomes.npy")
    for frac,gg in g.groupby("target_frac"):
        pos=gg.idx.to_numpy()
        m=d.iloc[pos].reset_index(drop=True)
        for role in [r for r in ["selected","binary","portfolio"] if r in roles]:
            C.placebos(m,raw[pos],m["arm_"+role].to_numpy(),out/"matched_portfolio",role+"_"+str(frac),args.replicates)
    save_json(out/"portfolio_complete.json",dict(freeze_sha=sha256(out/"freeze.json"),native_replay_sha=sha256(out/"native_receipt.json"),all_slots=len(slots)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps",nargs="+",choices=["freeze","score","portfolio"])
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--rehearse",action="store_true")
    p.add_argument("--replicates",type=int,default=199)
    args=p.parse_args()
    for step in args.steps:
        {"freeze":freeze,"score":gate_results,"portfolio":portfolio_results}[step](args)


if __name__=="__main__":
    main()
