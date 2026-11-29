"""Evaluate the saved GRU under alternative executable daily account states."""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit

from experiments.sixhour_lab.legacy_gc import upstream
from experiments.sixhour_lab.legacy import SCRATCH
from .fixed import schedule
from .market import DEST,commands
from .contexts import model_source


@njit
def run_native(emb,book,eligible,phase,contiguous,w1,b1,w2,b2,anchor,initial,min_equity,leverage,fee,
               margin_k=-1.,allow_change=None,head_equity=0.,penalty_equity=0.,action_costs=None,reference_cost=0.):
    cash=anchor
    pos=0
    halted=False
    turns=entries=stale=held_gaps=refused=0
    previous_segment=-1.
    n=len(emb)
    acts=np.full(n,9,np.int8)
    for i in range(n):
        decision_segment,fill_segment,mark_bid,mark_ask,one_bid,one_ask,two_bid,two_ask,top_bid,top_ask=book[i]
        if pos and (not np.isfinite(decision_segment) or decision_segment!=previous_segment):
            held_gaps+=1
        if not np.isfinite(mark_bid) or not np.isfinite(mark_ask):
            stale+=1
            acts[i]=pos
            previous_segment=decision_segment
            continue
        equity=cash+pos*(mark_bid if pos>0 else mark_ask)
        halted=halted or equity<=min_equity
        capacity=(mark_ask+mark_bid)/2<=leverage*equity and equity>min_equity
        if allow_change is not None and not allow_change[i] and phase[i]>0 and capacity and not halted:
            acts[i]=pos
            previous_segment=decision_segment
            continue
        x=np.zeros(68)
        x[:64]=emb[i]
        x[64+pos+1]=1.
        coordinate=head_equity if head_equity>0. else equity
        x[67]=np.log(max(.01,min(100.,coordinate/initial)))
        q=w2@np.maximum(w1@x+b1,0.)+b2
        desired=pos
        best=q[pos+1]
        if phase[i]==0 or halted or not capacity:
            desired=0
            best=q[1]
        for candidate in range(-1,2):
            allowed=candidate==0 or ((eligible[i] or candidate==pos) and phase[i]>0 and capacity and not halted)
            penalty=0.
            if margin_k>=0. and equity>0.:
                k=margin_k if margin_k>0. else (top_ask-top_bid)/2.
                denomination=penalty_equity if penalty_equity>0. else equity
                penalty=abs(candidate-pos)*k*10000./denomination
            if action_costs is not None and candidate!=pos and equity>0.:
                change=candidate-pos
                column=int(change>0)+2*int(abs(change)==2)
                quote_cost=action_costs[i,column]
                if not np.isfinite(quote_cost):
                    continue
                penalty+=abs(change)*(quote_cost-reference_cost)*10000./equity
            adjusted=q[candidate+1]-penalty
            if allowed and adjusted>best+1e-8:
                desired=candidate
                best=adjusted
        # Availability of a subsequent source candle is an audit flag, unseen by the actor.
        if desired!=0 and desired!=pos and not contiguous[i]:
            refused+=1
        delta=desired-pos
        if delta:
            if abs(delta)==1:
                price=one_ask if delta>0 else one_bid
            else:
                price=two_ask if delta>0 else two_bid
            if not np.isfinite(price) or fill_segment!=decision_segment:
                break
            cash-=delta*price+abs(delta)*fee/2
            turns+=abs(delta)
            entries+=int(desired!=0)
        acts[i]=desired
        pos=desired
        previous_segment=decision_segment
    known=acts[-1]!=9 and pos==0
    return cash-anchor if known else np.nan,turns,entries,stale,held_gaps,refused,acts


def run(cost=.1,friction_study=False,seed=31,source_dir=None,cache_dir=None,tag=None,training_encoder=False):
    root,data=model_source(cost,seed,source_dir,cache_dir)
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    from poi_strategy.replay import run_replay
    torch.set_num_threads(1)
    use_training=bool(cache_dir) or training_encoder
    device="cuda" if use_training and torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high" if use_training else "highest")
    dest=DEST/"hysteresis"/(tag or root.name) if friction_study else DEST
    dest.mkdir(exist_ok=True,parents=True)
    config=Config(**json.loads((root/"run_contract.json").read_text())["config"])
    assert config.quantity_oz==1 and abs(config.cost_per_fill_oz-cost)<1e-12
    norm=json.loads((root/"normalizer.json").read_text())
    features=data.manifest["feature_names"]
    model=ActionValue(features,range(len(features)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],dtype=np.float32),np.array(norm["std"],dtype=np.float32)).to(device).eval()
    market=commands("enriched_adaptive",root).merge(schedule(),on=["available_ms","day","week"],validate="one_to_one")
    source_check=[]
    daily=[]
    detail=[]
    cols=["decision_segment","fill_segment","decision_one_bid","decision_one_ask","fill_one_bid","fill_one_ask","two_bid","two_ask",
          "decision_bid","decision_ask"]
    variations=[("unmodified",-1.)]
    if friction_study:variations.extend([("fixed_0225",.225),("current_halfspread",0.)])
    baseline_equity={}
    if cache_dir:
        baseline_run=SCRATCH/f"seed{seed}_oneway{cost:g}"
        if (baseline_run/"weeks"/market.week.iloc[-1]/"enriched_adaptive_decisions.parquet").exists():
            baseline_equity=commands("enriched_adaptive",baseline_run).groupby("day").equity_before.first().to_dict()
    for week,weekly in market.groupby("week",sort=True):
        g=weekly.reset_index(drop=True)
        ids=data.time.searchsorted(g.available_ms.to_numpy())
        np.testing.assert_array_equal(data.time[ids],g.available_ms.to_numpy())
        model.load_state_dict(torch.load(root/"weeks"/week/"adaptive.pt",map_location=device,weights_only=True))
        emb=embeddings(model,data,ids)
        head=head_arrays(model)
        for day,d in g.groupby("day",sort=True):
            sel=d.index.to_numpy()
            ix=ids[sel]
            start=d.equity_before.iloc[0]
            assert int(d.previous_position.iloc[0])==0 and int(d.position.iloc[-1])==0
            args=[np.asarray(x[ix]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,
                                              data.phase,data.mechanical_side)]
            ref,eq,pos=run_replay(emb[sel],*args,*head,start,0,config.initial_equity,1.,cost,
                                  config.max_leverage,config.minimum_equity,0)
            diff=int((ref[:,1]!=d.position.to_numpy()).sum())
            valuation=eq-start-d.net_delta.sum()
            source_check.append(dict(day=day,decisions=len(d),action_differences=diff,valuation_difference=valuation))
            assert diff==0 and abs(valuation)<1e-6 and pos==0,(day,diff,valuation,pos,device)
            book=d[cols].to_numpy(float)
            anchors=[("source_open_equity",start),("start_10000",config.initial_equity)]
            if day in baseline_equity:anchors.append(("sibling_uncorrected_equity",baseline_equity[day]))
            for label,anchor in anchors:
                for rule,k,fee in [(rule,k,fee) for rule,k in variations for fee in (0.,.25,.50)]:
                    pnl,turns,entries,stale,gaps,refused,actions=run_native(emb[sel],book,
                        data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],*head,float(anchor),
                        config.initial_equity,config.minimum_equity,config.max_leverage,fee,k)
                    reached=actions!=9
                    differences=int(np.sum(actions[reached]!=d.position.to_numpy()[reached]))
                    daily.append(dict(week=week,day=day,anchor=label,rule=rule,rt=fee,spot=pnl,turnover=turns,entries=entries,
                        audited_clocks=int(reached.sum()),missing_decisions=stale,held_gaps=gaps,
                        source_noncontiguous_intents=refused,action_differences=differences,start_equity=anchor,
                        strict=pnl if stale==0 and gaps==0 else np.nan))
                    detail.append(pd.DataFrame(dict(available_ms=d.available_ms,day=day,week=week,anchor=label,rule=rule,
                        rt=fee,source_position=d.position,spot_position=pd.array([int(v) if v!=9 else None for v in actions],dtype="Int8"))))
    df=pd.DataFrame(daily)
    df.to_csv(dest/"actor_daily.csv",index=False)
    pd.DataFrame(source_check).to_csv(dest/"actor_parity.csv",index=False)
    pd.concat(detail,ignore_index=True).to_parquet(dest/"actor_commands.parquet",index=False,compression="zstd")
    sums=[]
    for (anchor,rt,rule),g in df.groupby(["anchor","rt","rule"]):
        for venue in ("spot","strict"):
            w=g.groupby("week")[venue].agg(["size","count","sum"])
            ok=w["size"]==w["count"]
            sums.append(dict(anchor=anchor,rt=rt,rule=rule,scope=venue,known_days=g[venue].count(),fully_known_weeks=ok.sum(),
                settled_day_sum=g[venue].sum(min_count=1),all_days=g[venue].sum(min_count=len(g)),
                complete_week_median=w.loc[ok,"sum"].median(),action_differences=g.action_differences.sum(),
                audited_clocks=g.audited_clocks.sum(),missing_decisions=g.missing_decisions.sum()))
    pd.DataFrame(sums).to_csv(dest/"actor_stats.csv",index=False)
    if friction_study:
        receipt=dict(root=str(root),cache=str(data.root),tag=tag,seed=seed,cost=cost,encoder_device=device,
                     matmul_precision=torch.get_float32_matmul_precision())
        if cache_dir:
            old=upstream();t=market.available_ms.to_numpy()
            before_ids=np.searchsorted(old.time,t);after_ids=np.searchsorted(data.time,t)
            np.testing.assert_array_equal(old.time[before_ids],data.time[after_ids])
            np.testing.assert_array_equal(old.source_row[before_ids],data.source_row[after_ids])
            assert old.manifest["feature_names"]==data.manifest["feature_names"]
            original=np.asarray(old.X[before_ids]);corrected=np.asarray(data.X[after_ids])
            same=(original==corrected)|(np.isnan(original)&np.isnan(corrected))
            modified=np.flatnonzero(~same.all(axis=0))
            check=np.load(DEST/"day_feature"/"correct_column.npy",mmap_mode="r")[before_ids]
            col=data.manifest["feature_names"].index("day_prefix_change_atr")
            receipt["changed_columns_on_5600"]=[data.manifest["feature_names"][i] for i in modified]
            receipt["independent_corrected_max_error"]=float(np.max(np.abs(check-corrected[:,col])))
            np.testing.assert_allclose(check,corrected[:,col],rtol=2e-7,atol=2e-5,equal_nan=True)
        (dest/"source.json").write_text(json.dumps(receipt,indent=2))
        parent=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
        dates=parent.loc[parent["spot_rt_0"].notna(),"day"]
        paired=[]
        for (anchor,fee),group in df.groupby(["anchor","rt"]):
            sub=group[group.day.isin(dates)].copy()
            complete=sub.groupby("day").spot.count().eq(len(variations))
            sub=sub[sub.day.isin(complete.index[complete])]
            for rule,g in sub.groupby("rule"):
                partial_week=g.groupby("week").spot.sum()
                n=g.groupby("week").size()
                paired.append(dict(anchor=anchor,rt=fee,rule=rule,reference_days=len(dates),joint_days=len(g),
                    net=g.spot.sum(),turnover=g.turnover.sum(),entries=g.entries.sum(),positive_days=g.spot.gt(0).sum(),
                    day_median=g.spot.median(),median_four_partial_weeks=partial_week.median(),
                    median_full_weeks=partial_week[n.eq(5)].median(),full_weeks=n.eq(5).sum()))
        pd.DataFrame(paired).to_csv(dest/"paired16.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--trained-cost",type=float,default=.1)
    parser.add_argument("--seed",type=int,default=31)
    parser.add_argument("--source-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--tag")
    parser.add_argument("--training-encoder",action="store_true")
    parser.add_argument("--friction-study",action="store_true")
    args=parser.parse_args()
    run(args.trained_cost,args.friction_study,args.seed,args.source_dir,args.cache_dir,args.tag,args.training_encoder)
