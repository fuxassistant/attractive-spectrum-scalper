"""Transfer the learned transaction-cost coordinate to causal native spot book costs."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import RESULT,SCRATCH
from experiments.sixhour_lab.legacy_gc import upstream
from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .market import DEST
from .threshold_audit import med_bounds


OUT=DEST/"fee_context"
TREATMENTS=("code_0","cost_020","cost_025","visible_spread","visible_nearest_train","first_day_mean","exact16_mean_diagnostic")


def encode_cost(cost):
    return np.clip((np.asarray(cost)-.225)/.025,-1.,1.).astype(np.float32)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    m=pd.read_parquet(DEST/"schedule.parquet",columns=["available_ms","day","week","decision_source_ns","decision_bid","decision_ask"])
    assert m.available_ms.is_unique and m.available_ms.is_monotonic_increasing
    seen=m.decision_source_ns.notna()
    assert (m.loc[seen,"decision_source_ns"].astype(np.int64)<=m.loc[seen,"available_ms"].to_numpy(np.int64)*1_000_000).all()
    assert m.loc[seen,"decision_ask"].gt(m.loc[seen,"decision_bid"]).all()
    fee=.125+(m.decision_ask-m.decision_bid)/2
    clipped=fee.clip(.20,.25)
    fixed=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    dates=set(fixed.loc[fixed.spot_rt_0.notna(),"day"])
    day=m.day.iloc[0]
    assert day<min(dates)
    calibrated=float(clipped[m.day.eq(day)].mean())
    matched=float(clipped[m.day.isin(dates)].mean())
    m["native_expected_per_side"]=fee
    m["clipped_expected_per_side"]=clipped
    m["reference16"]=m.day.isin(dates)
    m["code_0"]=np.float32(0.)
    m["cost_020"]=np.float32(-1.)
    m["cost_025"]=np.float32(1.)
    m["visible_spread"]=encode_cost(fee)
    m["visible_nearest_train"]=np.clip(np.floor(m.visible_spread+.5),-1.,1.).astype(np.float32)
    # Before the calibration day has ended, use the training midpoint.
    m["first_day_mean"]=np.where(m.day>day,encode_cost(calibrated),np.float32(0.))
    m["exact16_mean_diagnostic"]=encode_cost(matched)
    m.to_parquet(OUT/"decision_cost.parquet",index=False,compression="zstd")
    groups=[]
    for label,g in [("all20",m),("reference16",m[m.reference16]),*list(m.groupby("week"))]:
        raw=g.native_expected_per_side.dropna()
        z=g.loc[g.native_expected_per_side.notna(),"visible_spread"]
        groups.append(dict(scope=label,clocks=len(g),known=len(z),missing=len(g)-len(z),
            mean_per_side=raw.mean(),median_per_side=raw.median(),p05=raw.quantile(.05),p95=raw.quantile(.95),
            fraction_below_train=raw.lt(.20-1e-8).mean(),fraction_above_train=raw.gt(.25+1e-8).mean(),
            mean_code=z.mean(),median_code=z.median(),minus_one=z.le(-1+1e-6).sum(),plus_one=z.ge(1-1e-6).sum()))
    pd.DataFrame(groups).to_csv(OUT/"distribution.csv",index=False)
    receipt=dict(known=int(seen.sum()),clocks=len(m),scope="20 available cTrader dates",
        cutoff_day=day,calibration_clocks=int((m.day.eq(day)&seen).sum()),calibration_mean=calibrated,
        primary_days=sorted(dates),exact16_mean_retrospective=matched,
        real_broker_fee_per_fill_per_oz=.125,expected_cost="half current causal best spread plus .125 per side; clipped [.20,.25]",
        decision_receipt_sha256=hashlib.sha256(m[["available_ms","visible_spread"]].to_numpy().tobytes()).hexdigest())
    (OUT/"cost_receipt.json").write_text(json.dumps(receipt,indent=2))
    cost_forecast(m)


def cost_forecast(features):
    schedule=pd.read_parquet(DEST/"schedule.parquet",columns=["available_ms","decision_segment","fill_segment",
        "fill_bid","fill_ask","fill_one_bid","fill_one_ask","two_bid","two_ask"])
    d=features.merge(schedule,on="available_ms",validate="one_to_one").copy()
    valid=d.decision_segment.notna()&d.decision_segment.eq(d.fill_segment)
    d=d[valid]
    rows=[]
    for label,s in (("all20",d),("common16",d[d.reference16])):
        for size,prefix in ((1,"fill_one"),(2,"two")):
            for direction,sign,suffix in (("buy",1,"ask"),("sell",-1,"bid")):
                value=s[f"{prefix}_{suffix}"]
                ok=value.notna()
                p=s[ok]
                value=value[ok]
                for target,mid in (("side_crossing_at_fill",(p.fill_ask+p.fill_bid)/2),
                                   ("side_crossing_and_price_move",(p.decision_ask+p.decision_bid)/2)):
                    cash=.125+sign*(value-mid)
                    for condition in [*TREATMENTS,"visible_unclipped"]:
                        forecast=p.native_expected_per_side if condition=="visible_unclipped" else (.225+.025*p[condition].astype(float))
                        err=forecast-cash
                        rows.append(dict(scope=label,size=size,direction=direction,target=target,assumption=condition,known=len(p),
                            realized_mean=cash.mean(),forecast_mean=forecast.mean(),bias=err.mean(),mae=err.abs().mean(),
                            rmse=np.sqrt(np.mean(err**2)),median_absolute=err.abs().median(),p95_absolute=err.abs().quantile(.95),
                            correlation=cash.corr(forecast) if forecast.std()>1e-8 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"market_cost_forecast.csv",index=False)
    ordered=features.merge(schedule[["available_ms","decision_segment"]],on="available_ms",validate="one_to_one")
    following=ordered.shift(-1)
    connected=(following.available_ms-ordered.available_ms).eq(180000)&following.day.eq(ordered.day)&following.decision_segment.eq(ordered.decision_segment)
    known=connected&ordered.visible_spread.notna()&following.visible_spread.notna()
    serial=[]
    for label,s in (("all20",known),("common16",known&ordered.reference16)):
        for col in ("native_expected_per_side","clipped_expected_per_side"):
            here=ordered.loc[s,col];later=following.loc[s,col]
            diff=(later-here).abs()
            lo_band=np.clip(np.floor((here-.225)/.025+.5),-1.,1.)
            next_band=np.clip(np.floor((later-.225)/.025+.5),-1.,1.)
            serial.append(dict(scope=label,measure=col,pairs=len(here),lag1_correlation=here.corr(later),
                identical=(diff<1e-7).mean(),same_nearest_training_band=lo_band.eq(next_band).mean(),
                mean_absolute_change=diff.mean(),median_absolute_change=diff.median(),p95_absolute_change=diff.quantile(.95)))
    pd.DataFrame(serial).to_csv(OUT/"cost_transitions.csv",index=False)


def money(actions,market,fee,codes):
    previous=np.r_[0,actions[:-1]].astype(np.int16)
    delta=actions.astype(np.int16)-previous
    selected=(actions!=9)&(previous!=9)&(delta!=0)
    q=delta[selected]
    if not len(q):
        return dict(gross=0.,spread_cost=0.,depth_cost=0.,commission=0.,mid_movement=0.,native_cost_forecast=0.,injected_cost=0.)
    p=market.loc[selected]
    mid=(p.fill_ask+p.fill_bid).to_numpy()/2
    top=np.where(q>0,p.fill_ask,p.fill_bid)
    px=np.where(np.abs(q)==1,np.where(q>0,p.fill_one_ask,p.fill_one_bid),np.where(q>0,p.two_ask,p.two_bid))
    decision_mid=(p.decision_ask+p.decision_bid).to_numpy()/2
    native_cost=.125+(p.decision_ask-p.decision_bid).to_numpy()/2
    modeled=.225+.025*np.asarray(codes)[selected]
    return dict(gross=float(np.sum(-q*mid)),spread_cost=float(np.sum(q*(top-mid))),
        depth_cost=float(np.sum(q*(px-top))),commission=float(np.abs(q).sum()*fee/2),
        mid_movement=float(np.sum(q*(mid-decision_mid))),native_cost_forecast=float(np.sum(np.abs(q)*native_cost)),
        injected_cost=float(np.sum(np.abs(q)*modeled)))


def flat_values(e,head):
    w1,b1,w2,b2=head
    inputs=np.zeros((len(e),68),np.float64)
    inputs[:,:64]=e
    inputs[:,65]=1.
    return np.maximum(inputs@w1.T+b1,0.)@w2.T+b2


def run(seed):
    import torch
    name=f"feecontext_seed{seed}_oneway0.225"
    path=OUT/name
    path.mkdir(parents=True,exist_ok=True)
    data0=upstream("delayedfeed")
    costs=pd.read_parquet(OUT/"decision_cost.parquet")
    cost_table=costs.set_index("available_ms")
    cash={}
    records=[];actions=[];parity=[];encoder=[];advantages=[]
    source=SCRATCH/name
    norms=json.loads((source/"normalizer.json").read_text())
    assert np.isfinite(norms["mean"][-1]) and np.isfinite(norms["std"][-1]) and norms["std"][-1]>0
    for data,cfg,week,g,ids,unchanged,head,model in weekly_context(.225,seed,with_model=True,source_dir=source,cache_dir=SCRATCH/"feecontext/cache"):
        from poi_strategy.replay import run_replay
        names=data.manifest["feature_names"]
        assert len(names)==216 and names[:-1]==data0.manifest["feature_names"]
        np.testing.assert_array_equal(data.time[ids],data0.time[ids])
        original=np.array(data.X[ids],dtype=np.float32,copy=True)
        np.testing.assert_array_equal(original[:,:-1],data0.X[ids])
        np.testing.assert_array_equal(original[:,-1],np.zeros(len(ids),np.float32))
        np.testing.assert_allclose(model.mean[-1].item(),norms["mean"][-1],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(model.std[-1].item(),norms["std"][-1],rtol=1e-6,atol=1e-6)
        panel=cost_table.loc[g.available_ms]
        embeddings={}
        with torch.no_grad():
            for variant in TREATMENTS:
                x=original.copy()
                x[:,-1]=panel[variant].to_numpy(dtype=np.float32)
                z=model.encode(torch.as_tensor(x,device=next(model.parameters()).device)).cpu().numpy()
                embeddings[variant]=z
                encoder.append(dict(week=week,variant=variant,changed_clocks=(z!=unchanged).any(axis=1).sum(),
                    median_l2_change=np.median(np.linalg.norm(z-unchanged,axis=1)),max_abs=np.abs(z-unchanged).max()))
        np.testing.assert_array_equal(embeddings["code_0"],unchanged)
        qstate=g[["week","day","available_ms"]].copy()
        qstate["observable_eligible"]=np.isfinite(g.decision_bid)&data.eligible[ids]&(data.phase[ids]>0)
        qstate["reference16"]=panel.reference16.to_numpy()
        for condition,e in embeddings.items():
            q=flat_values(e,head)
            qstate[condition+"_short"]=q[:,0]-q[:,1]
            qstate[condition+"_long"]=q[:,2]-q[:,1]
            qstate[condition+"_best"]=np.maximum(q[:,0],q[:,2])-q[:,1]
        advantages.append(qstate)
        for day,h in g.groupby("day"):
            sel=h.index.to_numpy();ix=ids[sel]
            args=[np.asarray(v[ix]) for v in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase,data.mechanical_side)]
            start=h.equity_before.iat[0]
            orig,eq,pos=run_replay(unchanged[sel],*args,*head,start,0,cfg.initial_equity,1.,.225,cfg.max_leverage,cfg.minimum_equity,0)
            diff=int((orig[:,1]!=h.position.to_numpy()).sum());val=eq-start-h.net_delta.sum()
            assert diff==0 and pos==0 and abs(val)<1e-6,(name,day,diff,val)
            parity.append(dict(day=day,clocks=len(h),command_errors=diff,valuation_error=val))
            spell="first" if day<"2026-08-31" else "second"
            book=h[BOOK_FIELDS].to_numpy(float)
            for variant,e in embeddings.items():
                for anchor in ("daily_10000","spell_10000"):
                    for rule,k in (("unmodified",-1.),("fixed_0225",.225)):
                        for rt in (0.,.25,.5):
                            key=(spell,variant,rule,rt)
                            start=10000. if anchor=="daily_10000" else cash.get(key,10000.)
                            pnl=np.nan;units=entries=0;act=np.full(len(h),9,np.int8)
                            if np.isfinite(start):
                                pnl,units,entries,_,_,_,act=run_native(e[sel],book,data.eligible[ix],data.phase[ix],
                                    data.fill_contiguous[ix],*head,start,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,rt,k)
                            if anchor=="spell_10000":cash[key]=start+pnl
                            components=money(act,h,rt,panel[variant].to_numpy()[sel])
                            if np.isfinite(pnl):
                                assert abs(pnl-(components["gross"]-components["spread_cost"]-components["depth_cost"]-components["commission"]))<1e-6
                            records.append(dict(day=day,week=week,variant=variant,anchor=anchor,rule=rule,rt=rt,
                                start_equity=start,net=pnl,turnover=units,entries=entries,**components))
                            if rt==.25:
                                actions.append(pd.DataFrame(dict(day=day,available_ms=h.available_ms,variant=variant,anchor=anchor,rule=rule,position=act)))
    pd.DataFrame(records).to_csv(path/"daily.csv",index=False)
    pd.DataFrame(parity).to_csv(path/"parity.csv",index=False)
    pd.DataFrame(encoder).to_csv(path/"encoder.csv",index=False)
    qstate=pd.concat(advantages,ignore_index=True)
    qstate.to_parquet(path/"flat_advantages.parquet",index=False,compression="zstd")
    qs=[]
    for label,g in (("all20",qstate[qstate.observable_eligible]),("common16",qstate[qstate.observable_eligible&qstate.reference16])):
        for side in ("best","long","short"):
            lo=g["cost_020_"+side];mid=g["code_0_"+side];hi=g["cost_025_"+side]
            delta=hi-lo
            qs.append(dict(scope=label,measure=side,clocks=len(g),median_020=lo.median(),median_0225=mid.median(),median_025=hi.median(),
                median_high_minus_low=delta.median(),mean_high_minus_low=delta.mean(),p05_delta=delta.quantile(.05),p95_delta=delta.quantile(.95),
                high_cost_softens=(delta< -1e-8).sum(),high_cost_strengthens=(delta>1e-8).sum(),
                declines_both_steps=((lo>=mid-1e-8)&(mid>=hi-1e-8)).sum(),
                above_fixed_020=(lo>.225+1e-8).sum(),above_fixed_0225=(mid>.225+1e-8).sum(),above_fixed_025=(hi>.225+1e-8).sum()))
    pd.DataFrame(qs).to_csv(path/"flat_cost_sensitivity.csv",index=False)
    pd.concat(actions,ignore_index=True).to_parquet(path/"actions.parquet",index=False,compression="zstd")
    (path/"normalizer_receipt.json").write_text(json.dumps(dict(field=names[-1],mean=norms["mean"][-1],std=norms["std"][-1],
        raw_codes=[-1.,0.,1.],normalized_codes=[(v-norms["mean"][-1])/norms["std"][-1] for v in (-1.,0.,1.)],
        original_inputs_bitwise_identical=len(names)-1,cache=str(data.root),basis=str(data0.root)),indent=2))
    summary(seed)


def summary(seed):
    path=OUT/f"feecontext_seed{seed}_oneway0.225"
    d=pd.read_csv(path/"daily.csv")
    a=pd.read_parquet(path/"actions.parquet")
    dates=set(json.loads((OUT/"cost_receipt.json").read_text())["primary_days"])
    rows=[]
    for (anchor,rule,rt),panel in d.groupby(["anchor","rule","rt"]):
        for scope,sub in (("all20",panel),("common16",panel[panel.day.isin(dates)])):
            base=sub[sub.variant.eq("code_0")][["day","net"]].rename(columns={"net":"base"})
            mean=sub[sub.variant.eq("first_day_mean")][["day","net"]].rename(columns={"net":"constant"})
            all_known=sub.groupby("day").net.count()
            common=set(all_known.index[all_known.eq(len(TREATMENTS))])
            for variant,g in sub.groupby("variant"):
                full=g.dropna(subset=["net"])
                w=full.groupby("week").net.agg(["size","sum"])
                ws=w.loc[w["size"].eq(5),"sum"];lb,ub=med_bounds(ws,4)
                joint=full.merge(base,on="day",validate="one_to_one").merge(mean,on="day",validate="one_to_one").dropna(subset=["base","constant"])
                contrast=joint.net-joint.base
                diff=clocks=np.nan
                if rt==.25:
                    aa=a[a.anchor.eq(anchor)&a.rule.eq(rule)&a.day.isin(joint.day)]
                    aligned=aa[aa.variant.eq(variant)].merge(aa[aa.variant.eq("code_0")],on=["available_ms","day"],validate="one_to_one")
                    known=aligned.position_x.ne(9)&aligned.position_y.ne(9)
                    diff=int((known&aligned.position_x.ne(aligned.position_y)).sum());clocks=int(known.sum())
                rows.append(dict(scope=scope,anchor=anchor,rule=rule,rt=rt,variant=variant,known=len(full),net_known=full.net.sum(min_count=1),
                    complete_weeks=len(ws),calendar_median_low=lb,calendar_median_high=ub,joint_days=len(joint),joint_net=joint.net.sum(min_count=1),
                    all_variant_days=len(common),all_variant_net=full.loc[full.day.isin(common),"net"].sum(min_count=1),
                    joint_code0=joint.base.sum(min_count=1),joint_constant=joint.constant.sum(min_count=1),delta_code0=contrast.sum(min_count=1),
                    delta_constant=(joint.net-joint.constant).sum(min_count=1),better_code0=contrast.gt(1e-7).sum(),
                    positive=joint.net.gt(1e-7).sum(),without_best=joint.net.sum(min_count=1)-joint.net.max(),
                    gross=joint.gross.sum(),spread_cost=joint.spread_cost.sum(),depth_cost=joint.depth_cost.sum(),commission=joint.commission.sum(),
                    mid_movement=joint.mid_movement.sum(),native_cost_forecast=joint.native_cost_forecast.sum(),injected_cost=joint.injected_cost.sum(),
                    units=joint.turnover.sum(),entries=joint.entries.sum(),changed_commands=diff,compared_clocks=clocks))
    pd.DataFrame(rows).to_csv(path/"scores.csv",index=False)
    signals=pd.read_parquet(OUT/"decision_cost.parquet",columns=["available_ms","reference16","visible_nearest_train"])
    events=a.merge(signals,on="available_ms",validate="many_to_one").sort_values(["anchor","variant","rule","day","available_ms"])
    events["previous"]=events.groupby(["anchor","variant","rule","day"]).position.shift(fill_value=0)
    events["units"]=(events.position.astype(int)-events.previous.astype(int)).abs()
    events["entry"]=(events.position!=0)&(events.units!=0)
    events["reversal"]=events.units.eq(2)
    bracket=[]
    for (anchor,rule),panel in d[d.rt.eq(.25)].groupby(["anchor","rule"]):
        known=panel[panel.day.isin(dates)].groupby("day").net.count()
        shared=set(known.index[known.eq(len(TREATMENTS))])
        u=events[events.anchor.eq(anchor)&events.rule.eq(rule)&events.day.isin(shared)&events.reference16&
                 events.position.ne(9)&events.previous.ne(9)&events.visible_nearest_train.notna()]
        for (variant,band),g in u.groupby(["variant","visible_nearest_train"]):
            bracket.append(dict(anchor=anchor,rule=rule,variant=variant,observed_cost_band=band,common_dates=len(shared),
                clocks=len(g),units=g.units.sum(),new_entries=g.entry.sum(),direct_reversals=g.reversal.sum(),
                exposure_clocks=g.position.ne(0).sum(),turns_per_1000_clocks=1000*g.units.sum()/len(g)))
    pd.DataFrame(bracket).to_csv(path/"activity_by_observed_cost.csv",index=False)
    parent=pd.read_csv(DEST/"paper_transfer"/f"delayedfeed_seed{seed}_oneway0.225"/"daily.csv")
    joined=d[d.rt.eq(.25)].merge(parent[["anchor","rule","week","day","net","turnover"]],
        on=["anchor","rule","week","day"],suffixes=("","_single_cost"),validate="many_to_one")
    contrasts=[]
    for (anchor,rule,variant),g in joined.groupby(["anchor","rule","variant"]):
        for scope,section in (("all20",g),("common16",g[g.day.isin(dates)])):
            q=section.dropna(subset=["net","net_single_cost"])
            diff=q.net-q.net_single_cost
            contrasts.append(dict(scope=scope,anchor=anchor,rule=rule,variant=variant,joint_days=len(q),
                new=q.net.sum(min_count=1),single_cost=q.net_single_cost.sum(min_count=1),delta=diff.sum(min_count=1),
                better=diff.gt(1e-7).sum(),worse=diff.lt(-1e-7).sum(),new_turnover=q.turnover.sum(),single_turnover=q.turnover_single_cost.sum()))
    pd.DataFrame(contrasts).to_csv(path/"training_comparison.csv",index=False)
    terminal_sensitivity(seed)


def terminal_sensitivity(seed):
    path=OUT/f"feecontext_seed{seed}_oneway0.225"
    f=pd.read_parquet(path/"flat_advantages.parquet")
    data=upstream("delayedfeed")
    ix=np.searchsorted(data.time,f.available_ms)
    after=data.next_index[ix]
    keep=f.observable_eligible&f.reference16&data.terminal[after]&(data.time[after]-data.time[ix]==180000)&data.fill_contiguous[ix]&data.fill_contiguous[after]
    old=ix[keep];new=after[keep]
    rows=[]
    for side,direction in (("long",1),("short",-1)):
        move=direction*(data.fill[new]-data.fill[old])
        low=10000.*np.log1p((move-.40)/10000.)
        high=10000.*np.log1p((move-.50)/10000.)
        selected=f.loc[keep,["day","available_ms","cost_020_"+side,"cost_025_"+side]].copy()
        selected["side"]=side
        selected["exact_high_minus_low"]=high-low
        selected["estimated_high_minus_low"]=selected["cost_025_"+side]-selected["cost_020_"+side]
        rows.append(selected[["day","available_ms","side","exact_high_minus_low","estimated_high_minus_low"]])
    result=pd.concat(rows,ignore_index=True)
    assert (result.exact_high_minus_low<0).all()
    result.to_csv(path/"last_open_before_forced_exit.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.seed is None:prepare()
    else:run(args.seed)
