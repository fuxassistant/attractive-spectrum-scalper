"""Lineage and learning targets for a sampled corridor as it ages on an observed clock."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import corridor_data as cd, corridor_state as cs
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

NS=1_000_000_000
TACTIC=1  # .10W inset, .12W reclaim, .50W target, .10W hard stop, at most 540s
MEM=["sampled_age_s","mean_iou","last_iou","last_center_error_w","width_from_birth",
     "retests_with_both_walls","total_checks","prev_observed_cycles","retained_direction"]


def link(t,x,edges):
    n=len(t);out=np.full((n,3,2,len(MEM)),np.nan,np.float32)
    ids=np.full((n,3,2),-1,np.int64)
    for s,lookback in enumerate(cd.SCALES):
        for k in range(2):
            birth=-1;total_iou=0.;visits=checks=0
            for i in range(n):
                lo,hi=edges[i,s,k]
                if not np.isfinite(lo):birth=-1;continue
                w=hi-lo;state=x[i,s,k]
                ratio=error=0.
                if birth>=0:
                    plo,phi=edges[i-1,s,k]
                    prior=x[i-1,s,k];pw=phi-plo
                    # The older forecast is extrapolated for recognition only. Trading walls stay frozen at origin.
                    drift=prior[1]*pw*2/lookback*(t[i]-t[i-1])/NS
                    plo,phi=plo+drift,phi+drift
                    union=max(hi,phi)-min(lo,plo)
                    ratio=max(0.,min(hi,phi)-max(lo,plo))/max(union,.1)
                    error=((lo+hi)-(plo+phi))*.5/pw
                    if ratio<.50 or abs(error)>.50 or not .55<=w/pw<=1.80 or t[i]-t[i-1]!=180*NS:birth=-1
                if birth<0:
                    birth=i;total_iou=0.;visits=checks=0;ratio=error=0.
                checks+=1;total_iou+=ratio;visits+=int(state[3]>0 and state[4]>0)
                age=(t[i]-t[birth])/NS
                oldcycles=x[i-1,s,k,5] if i>birth else -1
                agrees=np.sign(state[1])==np.sign(x[birth,s,k,1])
                ids[i,s,k]=birth
                out[i,s,k]=[age,total_iou/max(1,checks-1),ratio,error,w/x[birth,s,k,0],
                            visits,checks,oldcycles,float(agrees)]
    return ids,out


def build_one(corpus,date):
    with np.load(corpus/(date+".npz")) as a:t,x,e,y=(a[n] for n in ("time","x","edges","y"))
    ids,life=link(t,x,e)
    rows=[]
    for s,lookback in enumerate(cd.SCALES):
        for tilt in range(2):
            alive=ids[:,s,tilt]>=0
            if not alive.any():continue
            idx=np.flatnonzero(alive)
            b=pd.DataFrame(x[idx,s,tilt],columns=cs.FEATURES)
            b[MEM]=life[idx,s,tilt]
            b["date"]=date;b["origin"]=t[idx];b["phase"]=idx%4;b["scale"]=lookback;b["tilted"]=bool(tilt)
            b["birth"]=t[ids[idx,s,tilt]]
            b["clock_index"]=idx
            raw=y[idx,s,tilt]
            r=np.maximum(.50,.25*x[idx,s,tilt,0])[:,None,None]
            st=raw[...,0];net=raw[...,1];mae=raw[...,2];dd=raw[...,3]
            unknown=st==2
            strict=(st==1)&(net>=.5*r-1.e-6)&(mae<=.75*r+1e-6)&(dd<=r+1e-6)
            favor=(st==1)&(net>1e-6)&(mae<=1.5*r+1e-6)&(dd<=2*r+1e-6)
            for name,ok in [("strict",strict),("favorable",favor)]:
                b[name+"_plans"]=ok.sum((1,2))
                # The lower and upper bounds coincide unless the missing outcomes can change existence.
                b[name+"_yes"]=ok.any((1,2))
                b[name+"_possible"]=(ok|unknown).any((1,2))
                for dire in [-1,1]:
                    b[name+("_long" if dire==1 else "_short")]=(ok&(raw[...,5]==dire)).any((1,2))
            b["unknown_plans"]=unknown.sum((1,2))
            b["reference_net"]=net[:,TACTIC,0]
            b["reference_status"]=st[:,TACTIC,0]
            b["reference_strict"]=strict[:,TACTIC,0];b["reference_favorable"]=favor[:,TACTIC,0]
            b["best_known_net"]=np.nanmax(np.concatenate([net.reshape(len(net),-1),np.zeros((len(net),1))],axis=1),axis=1)
            # Linkage endpoints are labels. A missing next frame or session end censors continuation.
            remaining=np.zeros(len(idx));seen=np.zeros(len(idx),bool)
            for group in b.groupby("birth",sort=False).indices.values():
                j=idx[group[-1]]
                remaining[group]=(j-idx[group])*180
                seen[group]=j+1<len(alive) and alive[j+1]
            b["remaining_observed_s"]=remaining;b["end_observed"]=seen
            rows.append(b)
    return pd.concat(rows,ignore_index=True)


def build(corpus,out):
    days=sorted(json.loads((corpus/"complete.json").read_text()))
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    frames=[]
    for date in days:
        frames.append(build_one(corpus,date))
    frame=pd.concat(frames,ignore_index=True)
    frame.to_parquet(out/"zone_snapshots.parquet",index=False,compression="zstd")
    groups=["date","scale","tilted","birth"]
    objects=frame.groupby(groups,as_index=False).agg(observed_age_s=("sampled_age_s","max"),
        snapshots=("origin","size"),end_observed=("end_observed","first"),peak_cycles_visible=("cycles","max"),
        strict_windows=("strict_yes","sum"),favorable_windows=("favorable_yes","sum"),
        best_known_net=("best_known_net","max"),censored_alternatives=("unknown_plans","sum"))
    objects.to_parquet(out/"zones.parquet",index=False,compression="zstd")
    frame["age_group"]=pd.cut(frame.sampled_age_s,[-1,0,180,540,100000],labels=["birth","3min","6-9min","12min+"])
    frame["iteration_group"]=np.where(frame.cycles.eq(0),"0",np.where(frame.cycles.eq(1),"1","2+"))
    frame["slope_group"]=np.where(frame.slope_half_w.abs()<.20,"flat",np.where(frame.slope_half_w>0,"up","down"))
    frame["compression_group"]=np.select([frame.compression>.3,frame.compression<-.3],["narrowing","widening"],default="stable")
    hist=[]
    for name in ["age_group","iteration_group","slope_group","compression_group"]:
        grouped=frame.groupby(["scale","tilted",name],observed=True).agg(
            snapshots=("origin","size"),known_fixed=("reference_net","count"),fixed_net_mean=("reference_net","mean"),
            fixed_strict=("reference_strict","mean"),fixed_favorable=("reference_favorable","mean"),
            strict_lower=("strict_yes","mean"),strict_upper=("strict_possible","mean"),
            favorable_lower=("favorable_yes","mean"),favorable_upper=("favorable_possible","mean"),
            hindsight_best_mean=("best_known_net","mean")).reset_index().rename(columns={name:"bin"}).assign(variable=name)
        hist.append(grouped)
    pd.concat(hist,ignore_index=True).to_csv(out/"quality_by_life.csv",index=False)
    write_json(out/"receipt.json",dict(source=sha256(Path(__file__)),upstream=sha256(corpus/"complete.json"),
        days=len(days),snapshots=len(frame),objects=len(objects),closed=int(objects.end_observed.sum()),
        cohort="Separate scales and tilted/flat organizers, overlapping snapshots. Window counts are not additive cash.",
        age="Observed time between linked 180s checks. Breaks into unsupported/too-thin geometry and session end are right censored."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("corpus",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();build(a.corpus,a.out)
