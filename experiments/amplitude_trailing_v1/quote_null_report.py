"""Paired native-day comparisons and moving-block bootstrap on frozen evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import seeded, write_json
from .quote_null_learn import ANCHOR, LATENCIES, NAMES, TARGETS, TRIGGERS, read_panel


def resampled_days(days, repeats=3000, length=5):
    """Moving contiguous blocks of observed trading dates; no circular endpoints."""
    rng=seeded("day-block-bootstrap",1811,days,repeats,length)
    length=min(days,length)
    starts=rng.integers(0,days-length+1,(repeats,int(np.ceil(days/length))))
    return (starts[:,:,None]+np.arange(length)).reshape(repeats,-1)[:,:days]


def interval(daily,day_ids,seed_ids=None):
    # daily indexed by seed, then date. The same dates are used across seeds.
    if seed_ids is None:
        values=np.nanmean(daily[0,day_ids],axis=1)
    else:
        values=np.nanmean(daily[seed_ids[:,:,None],day_ids[:,None,:]],axis=(1,2))
    lo,hi=np.nanquantile(values,[.025,.975])
    return float(np.nanmean(daily)),float(lo),float(hi)


def finite_means(values,days,include=None):
    ok=np.isfinite(values)
    if include is not None:
        ok &= include
    vals=np.bincount(days,weights=np.where(ok,values,0.),minlength=int(days.max()+1))
    count=np.bincount(days,weights=ok,minlength=len(vals))
    return np.divide(vals,count,out=np.full(len(vals),np.nan),where=count>0),count.astype(int)


def summarize_null(base,learn,out):
    dates=sorted(p.name for p in (base/"days").iterdir() if p.name>="2026-03-01" and not p.name.startswith("."))
    x,arr=read_panel(base,dates,False,fields=("net","status","dd","mae"))
    ids={w:np.array(sorted(ix,key=lambda i:x.decision_ns.iloc[i])) for w,ix in x.groupby("world").indices.items()}
    ref=ids["real"]
    if not all(np.array_equal(x.decision_ns.to_numpy()[ix],x.decision_ns.to_numpy()[ref]) for ix in ids.values()):
        raise ValueError("Worlds did not share the scheduled observation clocks")
    days,di=np.unique(x.date.to_numpy()[ref],return_inverse=True)
    dr=resampled_days(len(days))
    protocols=json.loads((base/"protocol.json").read_text())["config"]
    world_names=sorted(ids)
    seed_draw=seeded("null-seed-resample",1811).integers(0,len(protocols["seeds"]),(len(dr),len(protocols["seeds"])))
    individual=[]; contrasts=[]; receipts=[]
    decisions=pd.read_parquet(learn/"sealed_eval_decisions.parquet")
    transfer=pd.read_parquet(learn/"sealed_transfers.parquet",filters=[("donor","=","real")])
    if not np.array_equal(decisions.decision_ns.to_numpy(),x.decision_ns.to_numpy()) or not np.array_equal(decisions.world,x.world):
        raise ValueError("Evaluation rows no longer match sealed decisions")
    def contrasts_for(label,stat,lat,metric_values,selective=None):
        real=metric_values["real"]
        for b in protocols["block_seconds"]:
            nulls=[f"b{b:03d}_s{s:03d}" for s in protocols["seeds"]]
            rows=[]; counts=[]
            for w in nulls:
                inc=selective["real"] & selective[w] if selective else None
                mean,n=finite_means(real-metric_values[w],di,inc)
                rows.append(mean);counts.append(int(n.sum()))
            matrix=np.array(rows)
            mean,lo,hi=interval(matrix,dr,seed_draw)
            contrasts.append(dict(contract=label,metric=stat,latency=lat,block_seconds=b,
                                  n_dates=len(days),n_seeds=len(nulls),common_n_min=min(counts),
                                  common_n_max=max(counts),real_minus_mean_null=mean,ci_low=lo,ci_high=hi,
                                  min_seed_difference=float(np.nanmin(np.nanmean(matrix,axis=1))),
                                  max_seed_difference=float(np.nanmax(np.nanmean(matrix,axis=1)))))
    for li,lat in enumerate(LATENCIES):
        for ci,(entry_mode,target) in enumerate((m,t) for m in TRIGGERS for t in TARGETS):
            hard_ix=ci*5
            for j,name in enumerate(NAMES[1:],1):
                label=f"{entry_mode}_{target:.2f}_{name}"
                values={};dd={};filled={}
                for w in world_names:
                    ix=ids[w]
                    vh=arr[ix,li,hard_ix,:]
                    vt=arr[ix,li,hard_ix+j,:]
                    delta=vt[:,0]-vh[:,0]
                    fill=(vh[:,1]==1)&(vt[:,1]==1)
                    values[w]=delta
                    dd[w]=vt[:,2]-vh[:,2]
                    filled[w]=fill
                    daily,n=finite_means(delta,di)
                    mean,lo,hi=interval(daily[None,:],dr)
                    rk=np.maximum(.5,.25*x.width.to_numpy()[ix])
                    st=fill & (vt[:,0].round(8)>=(.5*rk).round(8)) & (vt[:,2].round(8)<=rk.round(8)) & (vt[:,3].round(8)<=(.75*rk).round(8))
                    fav=fill & (vt[:,0].round(8)>0)&(vt[:,2].round(8)<=(2*rk).round(8)) & (vt[:,3].round(8)<=(1.5*rk).round(8))
                    individual.append(dict(world=w,contract=label,latency=lat,scheduled=len(ix),
                        eligible=int(x.eligible.to_numpy()[ix].sum()),paired_known=int(n.sum()),paired_fill=int(fill.sum()),
                        sum_trail_net_known=float(np.nansum(vt[:,0])),sum_hard_net_known=float(np.nansum(vh[:,0])),
                        strict_filled=int(st.sum()),favorable_filled=int(fav.sum()),
                        delta_per_start=mean,ci_low=lo,ci_high=hi,
                        delta_per_paired_fill=float(delta[fill].mean()) if fill.any() else np.nan,
                        delta_drawdown_per_paired_fill=float(dd[w][fill].mean()) if fill.any() else np.nan))
                    if label=="reclaim_1.50_balanced":
                        receipts.extend(dict(date=d,world=w,latency=lat,contract=label,mean_delta=effect,n_known=int(nn))
                                        for d,effect,nn in zip(days,daily,n))
                contrasts_for(label,"net_per_scheduled_known",lat,values)
                # Optional both-world fill sets are post-event diagnostics, so
                # keep their distinct denominator and do not promote to primary.
                if label=="reclaim_1.50_balanced":
                    contrasts_for(label,"net_per_both_world_fill",lat,values,filled)
                    contrasts_for(label,"giveback_per_both_world_fill",lat,dd,filled)
        for family in ("exit","full"):
            metrics={}
            transfer_metrics={}
            for w in world_names:
                ix=ids[w]
                ar=decisions[family+"_arm"].to_numpy()[ix]
                pv=arr[ix,li,:,0]
                if family=="exit":
                    value=pv[np.arange(len(ix)),ANCHOR+ar]-pv[:,ANCHOR]
                    value[ar==0]=0.
                else:
                    value=np.where(ar==0,0.,pv[np.arange(len(ix)),np.maximum(ar-1,0)])
                metrics[w]=value
                shared=transfer.loc[transfer.world.eq(w)].sort_values("decision_ns")
                if not np.array_equal(shared.decision_ns,x.decision_ns.to_numpy()[ix]):
                    raise ValueError("Transferred decisions and replay origins differ")
                shared_arm=shared[family+"_arm"].to_numpy()
                if family=="exit":
                    shared_value=pv[np.arange(len(ix)),ANCHOR+shared_arm]-pv[:,ANCHOR]
                    shared_value[shared_arm==0]=0.
                else:
                    shared_value=np.where(shared_arm==0,0.,pv[np.arange(len(ix)),np.maximum(0,shared_arm-1)])
                transfer_metrics[w]=shared_value
                daily,n=finite_means(value,di)
                mean,lo,hi=interval(daily[None,:],dr)
                receipts.extend(dict(date=d,world=w,latency=lat,contract=f"learned_{family}",mean_delta=effect,n_known=int(nn))
                                for d,effect,nn in zip(days,daily,n))
                individual.append(dict(world=w,contract="learned_"+family,latency=lat,scheduled=len(ix),
                                       eligible=int(x.eligible.to_numpy()[ix].sum()),paired_known=int(n.sum()),
                                       nonbase=int((ar>0).sum()),delta_per_start=mean,ci_low=lo,ci_high=hi))
            contrasts_for("learned_"+family,"net_vs_base",lat,metrics)
            contrasts_for("fixed_real_model_"+family,"net_vs_base",lat,transfer_metrics)
    pd.DataFrame(individual).to_csv(out/"world_effects.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"real_minus_null.csv",index=False)
    pd.DataFrame(receipts).to_csv(out/"paired_day_outcomes.csv",index=False)


def summarize_synthetic(base,learn,out):
    dates=sorted(p.name for p in (base/"days").iterdir() if p.name>="2026-03-01")
    x,arr=read_panel(base,dates,True)
    decisions=pd.read_parquet(learn/"sealed_eval_decisions.parquet")
    if not np.array_equal(decisions.decision_ns,x.decision_ns) or not np.array_equal(decisions.world,x.world):
        raise ValueError("Synthetic freeze/order keys differ")
    day_values=[]
    for (world,date),ix in x.groupby(["world","date"]).indices.items():
        for li,lat in enumerate(LATENCIES):
            v=arr[ix,li,:,0]
            for target,index in [(0.5,10),(1.5,15)]:
                delta=v[:,index+2]-v[:,index]
                for cue in ("synthetic_busy","synthetic_reversal"):
                    z=x[cue].to_numpy()[ix].astype(bool)
                    pos=delta[z]; neg=delta[~z]
                    day_values.append(dict(world=world,date=date,latency=lat,target=target,cue=cue,
                                           positive=float(np.nanmean(pos)),negative=float(np.nanmean(neg)),
                                           interaction=float(np.nanmean(pos)-np.nanmean(neg))))
    d=pd.DataFrame(day_values)
    d.to_csv(out/"synthetic_day_effects.csv",index=False)
    rows=[]
    for keys,f in d.groupby(["world","latency","target","cue"]):
        vals=f.interaction.to_numpy()[None,:]
        mean,lo,hi=interval(vals,resampled_days(len(f)))
        rows.append(dict(zip(["world","latency","target","cue"],keys)) |
                    dict(n_days=len(f),mean_positive=f.positive.mean(),mean_negative=f.negative.mean(),
                         interaction=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(out/"synthetic_interactions.csv",index=False)
    a=d[(d.target==1.5)&(d.latency==100)&d.cue.eq("synthetic_busy")].pivot(index="date",columns="world",values="interaction")
    mean,lo,hi=interval((a.planted-a.placebo).to_numpy()[None,:],resampled_days(len(a)))
    write_json(out/"sensitivity.json",dict(statistic="busy-vs-quiet differential exit effect in planted minus placebo",
                                          mean=mean,ci_low=lo,ci_high=hi))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("learn",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--synthetic",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.synthetic:
        summarize_synthetic(args.base,args.learn,args.out)
    else:
        summarize_null(args.base,args.learn,args.out)
    write_json(args.out/"receipt.json",dict(status="COMPLETE",dataset_sha=sha256(args.base/"receipt.json"),
               learning_sha=sha256(args.learn/"receipt.json"),report_sha=sha256(Path(__file__)),
               hashes={p.name:sha256(p) for p in args.out.iterdir() if p.is_file()}))
