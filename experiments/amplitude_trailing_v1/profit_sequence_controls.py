"""Date-matched session inference and action-frequency placebos for frozen choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_select as S
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
from . import profit_sequence_portfolio as PF


def support_mask(meta):
    scale=meta.scale_s.map({180:0,360:1,540:2}).to_numpy()
    target=meta.target_frac.map({.5:0,.85:1}).to_numpy()
    if not np.isfinite(scale).all() or not np.isfinite(target).all():
        raise ValueError("Unknown sibling geometry")
    return (scale*4+(meta.side.to_numpy()<0)*2+target).astype(int)


def exchange_blocks(meta,style):
    """Return lists of fixed-shape matrices of row positions, one row per exchangeable unit."""
    m=meta.reset_index(drop=True).copy()
    m["hour2"]=(m.origin_ns//10**9%86400)//7200
    m["hour6"]=(m.gate_ns//10**9%86400)//21600
    m["sibling"]=support_mask(m)
    m["_pos"]=np.arange(len(m))
    if style=="side_scale_target":
        return [q.sort_values(["gate_ns","origin_ns"])._pos.to_numpy()[:,None]
                for _,q in m.groupby(["date","hour2","sibling"],sort=False)]
    if style=="origin_vector":
        keyed={}
        for (_,origin),g in m.sort_values(["date","origin_ns","sibling"]).groupby(["date","origin_ns"],sort=False):
            mask=tuple(g.sibling.tolist())
            if len(mask)!=len(set(mask)):
                raise ValueError("Repeated sibling")
            k=(g.date.iloc[0],g.hour2.iloc[0],mask)
            keyed.setdefault(k,[]).append(g._pos.to_numpy())
        return [np.stack(v) for v in keyed.values()]
    if style=="protocol_6h":
        return [q.sort_values(["gate_ns","origin_ns"])._pos.to_numpy()[:,None]
                for _,q in m.groupby(["date","hour6","side","target_frac"],sort=False)]
    if style=="session_shift":
        # Secondary coarser placebo to expose tiny primary cells; retains session, sibling and shape.
        return [q.sort_values(["gate_ns","origin_ns"])._pos.to_numpy()[:,None]
                for _,q in m.groupby(["date","sibling"],sort=False)]
    raise ValueError(style)


def shuffled(arms,groups,rng,random_permutation=False):
    new=arms.copy()
    for pos in groups:
        n=len(pos)
        if n>1:
            if random_permutation:
                new[pos]=arms[pos[rng.permutation(n)]]
                continue
            shift=int(rng.integers(0,n))
            if shift:
                new[pos]=arms[np.roll(pos,shift,axis=0)]
    return new


def return_stat(arms,raw,dates,complete):
    idx=np.arange(len(arms))
    delta=raw[idx,arms,0]-raw[:,0,0]
    known=np.isfinite(delta)
    ok=known&complete
    count=np.bincount(dates[ok],minlength=dates.max()+1)
    val=np.bincount(dates[ok],weights=delta[ok],minlength=len(count))
    return dict(day_equal_delta=float(np.mean(val[count>0]/count[count>0])),complete_total=float(delta[ok].sum()),
                available_pair_total=float(delta[known].sum()),complete_pairs=int(ok.sum()),
                partial_known_pairs=int((known&~complete).sum()),unknown_pairs=int((~known).sum()),
                nonhard=int((arms!=0).sum()))


def placebos(meta,raw,arms,folder,name,reps=199):
    folder.mkdir(exist_ok=True,parents=True)
    dates=pd.factorize(meta.date,sort=True)[0]
    ok=np.isfinite(raw).all(axis=(1,2))
    true=return_stat(arms,raw,dates,ok)
    rows=[]
    summaries=[]
    for j,style in enumerate(["side_scale_target","origin_vector","session_shift","protocol_6h"]):
        gs=exchange_blocks(meta,style)
        movable=sum(int(np.count_nonzero(np.ptp(arms[v],axis=0)))*len(v) for v in gs if len(v)>1)
        for i in range(reps):
            seed=56121+1000*j+i
            sh=shuffled(arms,gs,np.random.default_rng(seed),random_permutation=(style=="protocol_6h"))
            if not np.array_equal(np.bincount(sh,minlength=len(ORDERS)),np.bincount(arms,minlength=len(ORDERS))):
                raise ValueError("Frequency changed")
            stats=return_stat(sh,raw,dates,ok)
            rows.append(dict(policy=name,control=style,seed=seed,changed_actions=int((sh!=arms).sum()),**stats))
        z=np.array([rec["day_equal_delta"] for rec in rows if rec["control"]==style])
        m=np.median(z)
        summaries.append(dict(policy=name,control=style,days=len(np.unique(dates)),n=len(meta),
            movable_slots=movable,n_groups=len(gs),q025=np.quantile(z,.025),q50=m,q975=np.quantile(z,.975),
            gain_over_median=true["day_equal_delta"]-m,above_fraction=(1+(z>=true["day_equal_delta"]-1e-12).sum())/(len(z)+1),**true))
    pd.DataFrame(rows).to_csv(folder/(name+"_placebo_seeds.csv"),index=False)
    pd.DataFrame(summaries).to_csv(folder/(name+"_placebo_summary.csv"),index=False)
    return summaries


def moving_block_means(values,rng,draws=4000,block=5):
    values=np.asarray(values)
    n=len(values)
    ls=min(block,n)
    starts=rng.integers(0,n-ls+1,size=(draws,(n+ls-1)//ls))
    idx=(starts[:,:,None]+np.arange(ls)[None,None,:]).reshape(draws,-1)[:,:n]
    return values[idx].mean(axis=1)


def ci(meta,raw,arms,comparison,folder,role,seed=2341):
    idx=np.arange(len(arms))
    a,b=raw[idx,arms],raw[idx,comparison]
    ok=np.isfinite(a).all(1)&np.isfinite(b).all(1)
    r=meta.risk.to_numpy()
    ag,bg=M.targets(np.stack([b,a],1),r)[0].transpose(1,0,2)
    data=pd.DataFrame(dict(date=meta.date,known=ok,net=np.where(ok,a[:,0]-b[:,0],np.nan),
        mae=np.where(ok,a[:,1]-b[:,1],np.nan),drawdown=np.where(ok,a[:,2]-b[:,2],np.nan),
        holding=np.where(ok,a[:,3]-b[:,3],np.nan),
        strict=np.where(ok,bg[:,4]-ag[:,4],np.nan),favorable=np.where(ok,bg[:,5]-ag[:,5],np.nan),
        cut_early=np.where(ok,a[:,3]<b[:,3]-.000001,np.nan),
        avoided_loss=np.where(ok,(b[:,0]<0)&(a[:,0]>b[:,0]+1e-5),np.nan),
        sacrificed_gain=np.where(ok,(b[:,0]>0)&(a[:,0]<b[:,0]-1e-5),np.nan),
        adverse_quarter_r=np.where(ok,a[:,0]-b[:,0]<-.25*r,np.nan)))
    daily=data.groupby("date").mean(numeric_only=True)
    n_days=len(daily)
    rng=np.random.default_rng(seed)
    bootstrap=daily.to_numpy()[rng.integers(0,n_days,size=(4000,n_days))].mean(axis=1)
    blocks=moving_block_means(daily.to_numpy(),rng)
    rows=[]
    for j,col in enumerate(daily.columns):
        v=bootstrap[:,j]
        rows.append(dict(role=role,metric=col,paired_rows=int(ok.sum()),unknown_pairs=int((~ok).sum()),
            sessions=n_days,day_equal=daily[col].mean(),ci025=np.quantile(v,.025),ci975=np.quantile(v,.975),
            moving_5_session_ci025=np.quantile(blocks[:,j],.025),moving_5_session_ci975=np.quantile(blocks[:,j],.975)))
    folder.mkdir(exist_ok=True,parents=True)
    daily.to_csv(folder/(role+"_daily.csv"))
    pd.DataFrame(rows).to_csv(folder/(role+"_ci.csv"),index=False)
    return rows


def support_bounds(meta,raw,arms,comparison,role):
    """Unknown absolute PnL stays unknown; the incremental effect for identical actions is exactly 0."""
    ids=np.arange(len(arms))
    a=raw[ids,arms,0]
    b=raw[ids,comparison,0]
    observed=np.isfinite(a)&np.isfinite(b)
    equal=arms==comparison
    unidentified=~observed&~equal
    delta=np.where(observed,a-b,np.where(equal,0.,np.nan))
    risk=meta.risk.to_numpy()
    known_sum=float(np.nansum(delta))
    unknown_r=float(risk[unidentified].sum())
    rows=[]
    for bound in [.25,.5,1.,2.,4.]:
        rows.append(dict(role=role,rows=len(meta),data_complete_pairs=int(observed.sum()),
            identity_zero_added=int((equal&~observed).sum()),unidentified_different=int(unidentified.sum()),
            summed_causal_R_unidentified=unknown_r,observed_sum=known_sum,
            uniform_unobserved_R_to_zero=(-known_sum/unknown_r if unknown_r>0 else np.nan),
            scenario_max_abs_delta_R=bound,lower_total=known_sum-bound*unknown_r,upper_total=known_sum+bound*unknown_r))
    return rows


def devel(root,selected,reps):
    out=root/"development_controls"
    out.mkdir(exist_ok=True)
    d=json.loads((selected/"model_selection.json").read_text())
    configs=d["selected_configs"]["binary"]
    records=S.catalog(root)
    frames=[]
    seeds=[]
    for fold in T.FOLDS:
        chosen=[]
        seedinfo=[]
        for cfg in configs["configs"]:
            rec=next(r for r in records if r["kind"]=="binary" and r["cfg"]==cfg and r["fold"]==fold)
            f=pd.read_parquet(rec["path"]/"blocked_decisions.parquet")
            chosen.append(f)
            seedinfo.append(cfg["seed"])
        merged=chosen[0][KEY+["gate_ns"]].copy()
        merged["arm_binary"]=S.majority([c["arm_"+configs["rule"]].to_numpy() for c in chosen])
        mv=merged.arm_binary.to_numpy()
        for i,seed in enumerate(seedinfo):
            arm=chosen[i]["arm_"+configs["rule"]].to_numpy()
            for j,seed2 in enumerate(seedinfo):
                if j<=i:continue
                arm2=chosen[j]["arm_"+configs["rule"]].to_numpy()
                both=((arm!=0)&(arm2!=0)).sum()
                any_=((arm!=0)|(arm2!=0)).sum()
                seeds.append(dict(fold=fold,seed=seed,other_seed=seed2,agreement=np.mean(arm==arm2),
                    positive_jaccard=both/max(1,any_),vote_agreement=np.mean(mv==arm),coverage=np.mean(arm!=0),
                    other_coverage=np.mean(arm2!=0),increment_sum=chosen[i]["delta_"+configs["rule"]].sum(),
                    other_increment_sum=chosen[j]["delta_"+configs["rule"]].sum()))
        merged["fold"]=fold
        frames.append(merged)
    meta=pd.concat(frames,ignore_index=True)
    pd.DataFrame(seeds).to_csv(out/"independent_seeds.csv",index=False)
    meta.to_parquet(out/"binary_oof.parquet",index=False)
    raw=M.read_raw(meta)
    risk=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["risk"]) for d in meta.date.unique()],ignore_index=True)
    meta=meta.merge(risk,on=KEY,validate="one_to_one")
    arms=meta.arm_binary.to_numpy()
    placebos(meta,raw,arms,out,"binary",reps)
    ci(meta,raw,arms,np.zeros(len(meta),int),out,"binary_vs_hard")
    ci(meta,raw,arms,np.full(len(meta),ORDERS.index("tight"),int),out,"binary_vs_tight")
    stress=[]
    for ref,num in [("hard",0),("tight",ORDERS.index("tight"))]:
        stress.extend(support_bounds(meta,raw,arms,np.full(len(meta),num),ref))
    pd.DataFrame(stress).to_csv(out/"binary_unknown_stress.csv",index=False)
    clock=PF.sequential_inputs(SOURCE,sorted(meta.date.unique()))
    elig=clock[clock.gate_ns.ge(0)][KEY].merge(meta.reset_index(names="row"),on=KEY,validate="one_to_one")
    sub=elig.row.to_numpy()
    placebos(meta.iloc[sub].reset_index(drop=True),raw[sub],arms[sub],out,"binary_portfolio_gates",reps)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--selection",type=Path,required=True)
    a.add_argument("--root",type=Path,default=DEST)
    a.add_argument("--replicates",type=int,default=199)
    args=a.parse_args()
    devel(args.root,args.selection,args.replicates)
