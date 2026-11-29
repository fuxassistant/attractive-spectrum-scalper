"""Evaluate expert feasibility re-ranking on saved out-of-fold forecasts, without refitting or altering primary roles."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_select as S
from . import profit_sequence_replay as R
from . import profit_sequence_feasibility as E
from . import profit_sequence_controls as C
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
from experiments.amplitude_oracle_v1.run import sha256


def alignment(root,out,reps=199):
    actions=pd.read_parquet(out/"oof_expert_actions.parquet")
    observed=pd.read_parquet(root/"development_feasibility"/"feasible_gates.parquet")
    g=actions.merge(observed,on=KEY+["gate_ns"],how="left",validate="one_to_one")
    could=g[["can_"+k for k in ORDERS]].to_numpy(bool)
    arm=g.base.to_numpy()
    ii=np.arange(len(g))
    actual=int((~could[ii,arm]).sum())
    rows=[]
    for j,tag in enumerate(["side_scale_target","origin_vector","session_shift","protocol_6h"]):
        groups=C.exchange_blocks(g,tag)
        counts=[]
        moved=[]
        for i in range(reps):
            sh=C.shuffled(arm,groups,np.random.default_rng(89193+1000*j+i),random_permutation=tag=="protocol_6h")
            counts.append((~could[ii,sh]).sum())
            moved.append((arm!=sh).sum())
        rows.append(dict(control=tag,decisions=len(arm),nonhard=(arm!=0).sum(),actual_impossible=actual,
            median_impossible=np.median(counts),q025=np.quantile(counts,.025),q975=np.quantile(counts,.975),
            fraction_no_more_than_model=(1+np.count_nonzero(np.asarray(counts)<=actual))/(reps+1),median_changed_assignment=np.median(moved)))
    pd.DataFrame(rows).to_csv(out/"feasibility_alignment.csv",index=False)


def evaluate(root,selection,out,device):
    result=json.loads((selection/"model_selection.json").read_text())
    spec=result["selected_configs"]["expert_base"]
    kind=spec["kind"]
    sub={"direct":"cv","hurdle":"hurdle_cv"}[kind]
    dates=json.loads((SOURCE/"protocol.json").read_text())["dates"]
    out.mkdir(exist_ok=True,parents=True)
    frames=[]
    totals=[]
    raws=[]
    for fold,(a,b) in T.FOLDS.items():
        ds=[d for d in dates if a<=d<b]
        m,s=M.read_x(ds,root)
        raw=M.read_raw(m)
        geom=E.inputs(m)
        allowed,_=E.masks(geom)
        paths={}
        done=[]
        expected=[]
        for cfg in spec["configs"]:
            key=cfg["arch"]+"-"+M.signature(cfg)
            folder=root/sub/key/fold
            identity=json.loads((folder/"fit.json").read_text())
            train=identity.get("fit_dates",identity.get("train_dates"))
            tune=identity.get("inner_dates",identity.get("tune_dates"))
            if max(train)>=min(tune) or max(tune)>=min(ds):
                raise ValueError("Checkpoint chronology overlaps outer dates")
            paths[key]=folder
            done.append(dict(cfg=cfg,kind=kind,candidate=key))
            original=pd.read_parquet(folder/"blocked_decisions.parquet",columns=KEY+["arm_"+spec["rule"]])
            if not m[KEY].equals(original[KEY]):
                raise ValueError("OOF inputs mismatched")
            expected.append(original["arm_"+spec["rule"]].to_numpy())
        common=dict(models=list(paths),rule=spec["rule"])
        pseudo=dict(models=done,roles=dict(base=common,expert=common|{"mechanical_feasibility":True}),geometry_sha="inspected_oof")
        recon=R.read_only_predict(m,s,out,pseudo,device,checkpoint_paths=paths,geometry=geom)
        original=S.majority(expected)
        base=recon.arm_base.to_numpy()
        expert=recon.arm_expert.to_numpy()
        ix=np.arange(len(m))
        impossible=~allowed[ix,base]
        drop=np.where(impossible,0,base)
        if (~allowed[ix,expert]).any():
            raise AssertionError("Expert selected mechanically unreachable treatment")
        np.testing.assert_allclose(raw[ix,drop],raw[ix,base],atol=2e-6,rtol=0,equal_nan=True)
        q=m[KEY+["gate_ns","risk"]].copy()
        q["fold"]=fold
        q["original_arm"]=original
        q["base"]=base
        q["expert"]=expert
        q["drop_only"]=drop
        q["base_was_impossible"]=impossible
        for role in ["base","expert"]:
            for grade in ["strict","favorable"]:
                q["p_"+role+"_"+grade]=recon["pred_"+role+"_"+grade].to_numpy()
        frames.append(q)
        raws.append(raw)
        ok=np.isfinite(raw).all((1,2))
        delta=raw[ix,expert,0]-raw[ix,base,0]
        totals.append(dict(fold=fold,gates=len(m),outer_sessions=len(ds),complete_all=int(ok.sum()),
            original_action_replay_differences=int((base!=original).sum()),impossible_baseline=int(impossible.sum()),
            reranked=int((base!=expert).sum()),reranked_nonhard=int(((base!=expert)&(expert!=0)).sum()),
            incremental_total=float(delta[ok].sum()),increment_positive=int((delta[ok]>1e-6).sum()),increment_negative=int((delta[ok]<-1e-6).sum())))
    panel=pd.concat(frames,ignore_index=True)
    raw=np.concatenate(raws)
    panel.to_parquet(out/"oof_expert_actions.parquet",index=False)
    pd.DataFrame(totals).to_csv(out/"oof_expert_comparison.csv",index=False)
    C.ci(panel,raw,panel.expert.to_numpy(),panel.base.to_numpy(),out,"expert_vs_model")
    C.ci(panel,raw,panel.drop_only.to_numpy(),panel.base.to_numpy(),out,"drop_only_vs_model")
    save_json(out/"receipt.json",dict(family=result["roles"]["expert_base"],model_selection_sha=sha256(selection/"model_selection.json"),
        inference_device=device,eligible_gate_count=len(panel),seeds=spec["vote_seeds"],
        total_native_or_time_pruned=int(panel.base_was_impossible.sum()),reranked=int((panel.expert!=panel.base).sum()),
        baseline_replay_action_disagreements=int((panel.base!=panel.original_arm).sum()),
        rule="Apply mechanical reachability per seed before hard-first majority vote. Drop-only switches an unreachable baseline to identical hard."))
    alignment(root,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--selection",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--alignment-only",action="store_true")
    a=p.parse_args()
    if a.alignment_only:alignment(a.root,a.output)
    else:evaluate(a.root,a.selection,a.output,a.device)
