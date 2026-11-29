"""Train the same continuation head with an asymmetric loss on new paid exposure."""
import argparse
import copy
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .legacy import REPO, RESULT, SCRATCH
from .legacy_gc import upstream


def switch_loss(predicted,observed,new_exposure,extra):
    element=F.smooth_l1_loss(predicted,observed,reduction="none")
    weights=torch.where(new_exposure,1.+extra*torch.sign(predicted.detach()-observed),1.)
    return (element*weights).mean()


def fit(model,data,indices,config,iterations,cutoff,progress,tag,extra=.5,fee_context=False):
    from poi_strategy.learner import _tensor,legal_actions
    device=next(model.parameters()).device
    model.train()
    if model.visit_gru is not None:
        model.visit_gru.flatten_parameters()
    optim=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(config.seed+int(cutoff//86400000))
    if fee_context:
        fee_rng=np.random.default_rng(config.seed+int(cutoff//86400000)+991661)
        assert data.manifest["feature_names"][-1]=="expected_one_way_cost_level"
    assert np.all(data.time[indices]<cutoff) and np.all(data.label_known[indices]<cutoff)
    start=time.monotonic()
    losses=[]
    for iteration in range(iterations):
        target=copy.deepcopy(model).eval()
        if target.visit_gru is not None:
            target.visit_gru.flatten_parameters()
        sums=np.zeros(3)
        count=0
        batches=list(range(0,len(indices),config.batch_size))
        rng.shuffle(batches)
        for offset in batches:
            ids=indices[offset:offset+config.batch_size]
            after=np.asarray(data.next_index[ids])
            raw=_tensor(data.X[ids],device)
            next_raw=_tensor(data.X[after],device)
            cost=config.cost_per_fill_oz
            if fee_context:
                # All nine position/action comparisons at a state share one quoted cost.
                # The continuation faces the same execution regime for this sampled transition.
                u=_tensor(fee_rng.integers(-1,2,size=len(ids)),device)
                raw[:,-1]=u
                next_raw[:,-1]=u
                cost=(config.cost_per_fill_oz+.025*u)[:,None,None]
            equity=_tensor(config.initial_equity*rng.choice([.35,.7,1.,1.5,2.5],len(ids)),device)
            positions=torch.tensor([-1,0,1],device=device).expand(len(ids),3)
            action=torch.tensor([-1,0,1],device=device).expand(len(ids),3,3)
            old=positions.unsqueeze(-1).expand(-1,-1,3)
            continuous=_tensor(data.fill_contiguous[ids],device,torch.bool)[:,None,None]
            effective=torch.where((action!=0)&(action!=old)&~continuous,old,action)
            prefill=_tensor(data.fill[ids]-data.close[ids],device)[:,None,None]
            movement=_tensor(data.next_close[ids]-data.fill[ids],device)[:,None,None]
            profit=config.quantity_oz*(old*prefill+effective*movement-cost*(effective-old).abs())
            next_equity=equity[:,None,None]+profit
            reward=config.reward_scale*torch.log((next_equity/equity[:,None,None]).clamp(min=.001))
            with torch.no_grad():
                qnext=target.account_q(target.encode(next_raw),effective,next_equity,config.initial_equity)
                allowed=legal_actions(effective,next_equity,_tensor(data.eligible[after],device,torch.bool),
                     _tensor(data.phase[after],device,torch.int64),_tensor(data.close[after],device),config)
                value=qnext.masked_fill(~allowed,-1e8).max(dim=-1).values
                terminal=_tensor(data.terminal[ids],device,torch.bool)[:,None,None]
                y=reward+torch.where(terminal|(next_equity<=config.minimum_equity),0.,value)
            embedding=model.encode(raw)
            pred=model.account_q(embedding,positions,equity[:,None].expand(-1,3),config.initial_equity)
            allowed=legal_actions(positions,equity[:,None].expand(-1,3),_tensor(data.eligible[ids],device,torch.bool),
                         _tensor(data.phase[ids],device,torch.int64),_tensor(data.close[ids],device),config)
            value_loss=F.smooth_l1_loss(pred[allowed],y[allowed])
            ref=torch.arange(3,device=device)[None,:,None].expand(len(ids),-1,1)
            ref=torch.where(allowed.gather(-1,ref),ref,torch.ones_like(ref))
            pred_adv=pred-pred.gather(-1,ref)
            true_adv=y-y.gather(-1,ref)
            exposure=(effective!=old)&(effective!=0)
            advantage=switch_loss(pred_adv[allowed],true_adv[allowed],exposure[allowed],extra)
            route_ok=(np.abs(data.route_label[ids])==1)&(data.route_known[ids]<cutoff)
            if route_ok.any():
                mask=_tensor(route_ok,device,torch.bool)
                observed=_tensor((data.route_label[ids][route_ok]>0).astype(int),device,torch.long)
                auxiliary=F.cross_entropy(model.route_head(embedding[mask]),observed)
            else:
                auxiliary=pred.sum()*0
            loss=value_loss+.5*advantage+.05*auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError(tag)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optim.step()
            sums+=np.array([float(value_loss.detach()),float(advantage.detach()),float(auxiliary.detach())])*len(ids)
            count+=len(ids)
        losses.append((sums/max(count,1)).tolist())
        progress("training",model=tag,iteration=iteration+1,iterations=iterations,train_rows=len(indices),
                 value_loss=losses[-1][0],advantage_loss=losses[-1][1],auxiliary_loss=losses[-1][2])
    model.eval()
    return dict(rows=len(indices),iterations=iterations,losses=losses,seconds=time.monotonic()-start,
                max_label_known_ms=int(data.label_known[indices].max()),cutoff_ms=int(cutoff),
                exposure_optimism_weight=1.+extra,exposure_pessimism_weight=1.-extra,conditioned_on_cost=fee_context,
                action_branches_per_state=9,account_equity_multipliers=[.35,.7,1.,1.5,2.5],
                grouped_advantage_vs_hold=True,continuation_backup=True,consumed_features=model.indices,
                ordered_visit_tokens=model.ordered,
                auxiliary_mature_rows=int(((np.abs(data.route_label[indices])==1)&(data.route_known[indices]<cutoff)).sum()))


def verify(data):
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,fit as original
    cfg=Config(seed=31,cost_per_fill_oz=.225)
    cutoff=pd.Timestamp(cfg.train_end).value//1000000
    ids=data.train_indices(cutoff)[-4096:]
    names=data.manifest["feature_names"]
    norm=json.loads((SCRATCH/"correctday_seed31_oneway0.225/normalizer.json").read_text())
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    # The CPU is deterministic for this equivalence check. WFV uses the original CUDA high mode.
    a=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                  np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32))
    b=copy.deepcopy(a)
    run=(data,ids,cfg,2,cutoff,lambda *a,**k:None,"parity")
    old=original(a,*run)
    new=fit(b,*run,extra=0.)
    delta=max((a.state_dict()[k]-b.state_dict()[k]).abs().max().item() for k in a.state_dict())
    assert delta<1e-7 and np.allclose(old["losses"],new["losses"],atol=1e-8,rtol=0.)
    return dict(rows=len(ids),fitted_tensors=len(a.state_dict()),max_weight_difference=delta,
                cpu_losses=old["losses"],latest=int(data.label_known[ids].max()),cutoff=cutoff)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[31,73])
    a=p.parse_args()
    due=datetime.fromisoformat(a.until)
    data=upstream("correctday_seed31_oneway0.225")
    proof=verify(data)
    from poi_strategy import pipeline
    from poi_strategy.learner import fit as original
    from .legacy_corrected import fit_one
    from .legacy_turnover import run as switches
    from .legacy_native_margin import run as native
    pipeline.fit=lambda *args: original(*args) if args[-1]=="core" else fit(*args)
    recipe=dict(baseline="correctday, seed matched, .225 per side",overestimate_new_exposure_weight=1.5,
                underestimate_new_exposure_weight=.5,value_loss_weight=1.,advantage_loss_weight=.5,auxiliary_weight=.05,
                parity=proof,upstream_sha256=hashlib.sha256((REPO/"src/poi_strategy/learner.py").read_bytes()).hexdigest(),
                modified_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RESULT/"cautious_manifest.json").write_text(json.dumps(recipe,indent=2))
    for seed in a.seeds:
        if (due-datetime.now(timezone.utc)).total_seconds()<1800:
            break
        fit_one(SCRATCH/"correctday/cache",seed,.225,prefix="cautious")
        key=f"cautious_seed{seed}_oneway0.225"
        switches(seed,.225,[.225,.25],due,source_key=key)
        depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
        for mode in ("daily_clock","spell_clock"):
            native(seed,.225,due,depth_path=depth,tag="all_"+mode,source_key=key,account_mode=mode)
