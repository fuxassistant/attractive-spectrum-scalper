"""Reload saved network/scaler state, poison unallowed metadata, and reproduce sealed gate choices using X only."""
import argparse
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_hurdle as H
from . import profit_sequence_binary as B
from . import profit_sequence_select as S
from . import profit_sequence_final as F
from . import profit_sequence_feasibility as E
from .profit_sequence_data import DEST,KEY,PRICE,FLOW,STATIC,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd
import torch


def read_only_predict(meta,seq,out,freeze,device,checkpoint_paths=None,geometry=None):
    if not meta.index.equals(pd.RangeIndex(len(meta))):
        raise ValueError("Expected a position-indexed inference frame")
    def denied(*args,**kwargs):
        raise AssertionError("Inference attempted to open raw outcome targets")
    previous=M.read_raw
    M.read_raw=denied
    try:
        pred={}
        idx=np.arange(len(meta))
        for record in freeze["models"]:
            cfg=record["cfg"]
            kind=record["kind"]
            name=record["candidate"]
            folder=(checkpoint_paths or {}).get(name,out/"models"/name)
            M.configure(cfg["seed"],device)
            if device=="cpu":
                torch.set_num_threads(1)
            feature_count=2*len(M.channel_ids(cfg["mode"]))
            static_count=2*len(STATIC)
            if kind=="direct":
                model=M.TemporalNet(feature_count,static_count,cfg).to(device)
                model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
                with np.load(folder/"scale.npz") as sc:
                    scale=dict(sc)
                vals=T.predict(meta,seq,idx,cfg,model,scale,device)
            elif kind=="hurdle":
                model=H.Hurdle(feature_count,static_count,cfg).to(device)
                model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
                with np.load(folder/"sca.npz") as sc:
                    scale=dict(sc)
                props={k:T.torch_data(scale[k],device) for k in ["amount","prevalence","risk_mean","risk_sd","delta_sd"]}
                vals,_=H.predict(meta,H.warped_paths(seq,cfg["clock"]),idx,cfg,(model,scale,props),device)
            elif kind=="binary":
                model=B.Binary(feature_count,static_count,cfg).to(device)
                model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
                with np.load(folder/"scales.npz") as sc:
                    scale=dict(sc)
                props={k:scale[k] for k in ["abs_mean","risk_mu","risk_sd"]}
                vals,_=B.predict(meta,seq,idx,cfg,(model,scale,props),device)
            else:
                raise ValueError(kind)
            pred[name]=vals
        outcome=meta[KEY+["gate_ns"]].copy()
        prior=None
        if freeze.get("prior_risk_sha"):
            prior=outcome.merge(pd.read_parquet(out/"gate_prior_risk.parquet"),on=KEY+["gate_ns"],how="left",validate="one_to_one")
        feasible=None
        if freeze.get("geometry_sha"):
            geom=geometry if geometry is not None else pd.read_parquet(out/"gate_geometry.parquet")
            aligned=meta[KEY+["gate_ns"]].merge(geom,on=KEY+["gate_ns"],validate="one_to_one",how="left")
            feasible,_=E.masks(aligned)
        for role,info in freeze["roles"].items():
            if "constant" in info:
                arm=np.full(len(meta),info["constant"],int)
            else:
                ps=[pred[k] for k in info["models"]]
                if info.get("mechanical_feasibility"):
                    arm=S.majority([E.choose(p,meta.risk.to_numpy(),info["rule"],feasible) for p in ps])
                else:
                    arm=S.majority([M.pick(p,meta.risk.to_numpy(),info["rule"]) for p in ps])
                p=np.mean(ps,axis=0)[idx,arm]
                for k,field in enumerate(M.REGRESSION+M.EVENTS):
                    outcome["pred_"+role+"_"+field]=p[:,k]
                if prior is not None:
                    for grade,j in [("strict",4),("favorable",5)]:
                        outcome["pred_"+role+"_"+grade+"_budgeted"]=np.where(prior[grade+"_still_possible"],p[:,j],0.)
            outcome["arm_"+role]=arm
        return outcome
    finally:
        M.read_raw=previous


def audit(root,out,device=None):
    f=F.load_seal(out)
    if device is None:
        device=f.get("device","cpu")
    m,s=M.read_x(f["evaluation_dates"],root)
    frozen=pd.read_parquet(out/"gated_decisions.parquet")
    rng=np.random.default_rng(89213)
    receipts=[]
    for style in ["canonical","permuted_poison"]:
        indices=np.arange(len(m)) if style=="canonical" else rng.permutation(len(m))
        inp=m.iloc[indices].reset_index(drop=True)
        if style=="permuted_poison":
            for c in ["net_hard","net_tight","mae_tight","dd_tight","reason_hard","hold_tight","future_side","future_winning_arm"]:
                inp[c]=rng.standard_normal(len(inp))*1000
            inp["entry_price"]=rng.normal(0,1e3,len(inp))
            inp["fill_offset"]=rng.integers(0,10**13,len(inp))
        recon=read_only_predict(inp,s[indices],out,f,device)
        actual=recon.iloc[np.argsort(indices)].reset_index(drop=True)
        if not actual[KEY+["gate_ns"]].equals(frozen[KEY+["gate_ns"]]):
            raise AssertionError("Inference key mismatch")
        for role in f["roles"]:
            a=frozen["arm_"+role].to_numpy()
            b=actual["arm_"+role].to_numpy()
            cols=[c for c in frozen if c.startswith("pred_"+role+"_")]
            diff=float(np.abs(actual[cols].to_numpy()-frozen[cols].to_numpy()).max()) if cols else 0.
            receipts.append(dict(style=style,role=role,rows=len(a),action_mismatches=int((a!=b).sum()),
                maximum_prediction_abs_difference=diff,pass_prediction=bool(diff<3e-5)))
    status=not any(r["action_mismatches"] or not r["pass_prediction"] for r in receipts)
    save_json(out/("x_only_replay_"+device+".json"),dict(status="PASS" if status else "FAIL",models=len(f["models"]),
        freeze_sha=sha256(out/"freeze.json"),choices_sha=sha256(out/"gated_decisions.parquet"),device=device,
        read_raw_during_inference="forbidden by sentinel",records=receipts))
    if not status:
        raise AssertionError("Frozen inference diverged; see replay receipt")
    return receipts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"])
    a=p.parse_args()
    audit(a.root,a.output,a.device)
