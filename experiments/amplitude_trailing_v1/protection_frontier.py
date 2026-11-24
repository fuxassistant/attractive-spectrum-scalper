"""Price of protecting peak gains, with an independently calibrated holding-time control."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor

from experiments.amplitude_oracle_v1 import episodes, kernel as base
from .build import sha256,write_json
from .profit_search import FOLDS

NS=10**9
CAPS=np.array([1,2,3,5,8,12,20,30,45,60,90,150,240,360,540])
STOP_IDS=[0,1,2,3,4,5,6,7,8,9,10,11,12,13]
NAMES=[str(i) for i in STOP_IDS]+["timeout_"+str(n) for n in CAPS]
GRID=[(0.,0.),(.10,0.),(.25,0.),(.50,0.),(1.,0.),(2.,0.),(0.,.5),(.5,.5)]
METRICS=["net","mae","giveback","hold_s"]
XCOL=["risk_unit","side","width","spread","position_frac","iterations","low_visits","high_visits","outside_fraction",
      "path_efficiency","center_crossings","width_change_frac","center_shift_frac","liquidation_cost","wait_seconds","reward_at_fill","stop_space"]


def causal_entries(study,date):
    base_dir=study/"days"/date
    o=pd.read_parquet(base_dir/"origins.parquet")
    # Fill metadata itself is observable once the common return-confirmed entry has executed.
    ent=pd.read_parquet(base_dir/"entries.parquet")
    f=ent[ent.entry_mode.eq("return") & ent.entry_status.eq(1)].merge(o,on=["date","origin_id"],validate="many_to_one")
    f=f[f.side.eq(np.where(f.position_frac.le(.5),1,-1))].copy()
    native=episodes.load_native(date)
    fill=f.origin_id.to_numpy()*NS+f.entry_offset_ns.to_numpy()
    ix=np.searchsorted(native.t_ns,fill,side="right")-1
    if not np.allclose(f.entry_price,np.where(f.side.eq(1),native.ask[ix],native.bid[ix]),rtol=0,atol=1e-8):
        raise ValueError("Common entry differs from vendor-side quote")
    f["liquidation_cost"]=native.ask[ix]-native.bid[ix];f["wait_seconds"]=f.entry_offset_ns/NS
    f["reward_at_fill"]=f.side*(f.target_level-f.entry_price)
    f["stop_space"]=f.side*(f.entry_price-f.stop_level)
    return f.reset_index(drop=True),native


def outcomes(study,date,frame,native):
    old=pd.read_parquet(study/"days"/date/"outcomes.parquet",columns=["entry_id","policy_id","status",*METRICS])
    ids=frame.entry_id.to_numpy()
    y=np.empty((len(ids),len(NAMES),5))
    for i,p in enumerate(STOP_IDS):
        x=old[old.policy_id.eq(p)].set_index("entry_id").loc[ids]
        y[:,i]=x[["status",*METRICS]].to_numpy()
    t=native.t_ns
    ends=np.r_[np.flatnonzero(native.segment[1:]!=native.segment[:-1])+1,len(t)]
    for i,row in enumerate(frame.itertuples()):
        o=row.origin_id*NS;fill=o+row.entry_offset_ns;q=np.searchsorted(t,fill,side="right")-1
        last=min(ends[np.searchsorted(ends,q,side="right")],np.searchsorted(t,fill+546*NS,side="right"))
        for j,seconds in enumerate(CAPS):
            pars=np.array([row.side,0.,0.,row.target_level,row.stop_level,seconds,0.,0.])
            rr=np.full(12,np.nan)
            base._position(t[q:last],native.bid[q:last],native.ask[q:last],0,fill,o,pars,100_000_000,.30,5*NS,rr)
            y[i,len(STOP_IDS)+j]=rr[[0,3,4,6,2]]
    if not np.allclose(y[:,0],y[:,-1],rtol=0,atol=1e-6,equal_nan=True):raise ValueError("Original 540s hard replay changed")
    return y


def prepare(study,dates,with_y):
    frames=[];ys=[]
    for d in dates:
        f,book=causal_entries(study,d);frames.append(f[["date","entry_id",*XCOL]])
        if with_y:ys.append(outcomes(study,d,f,book))
    return pd.concat(frames,ignore_index=True),np.concatenate(ys) if ys else None


def xarray(f):
    return np.nan_to_num(f[XCOL].to_numpy(dtype="float32"),nan=-999.)


def utilities(v,lmb,mu):
    return v[...,0]-lmb*v[...,2]-mu*v[...,1]


def model(f,y,leaves):
    # Train only paired differences to HARD on the exact same executable entry. All money and risks retain USD/oz.
    full=np.isfinite(y[:,:,1:4]).all((1,2))
    delta=y[full,:,1:4]-y[full,:1,1:4]
    dates=f.loc[full,"date"];cnt=dates.map(dates.value_counts()).to_numpy()
    clf=ExtraTreesRegressor(n_estimators=80,max_leaf_nodes=leaves,min_samples_leaf=40,max_features=.75,
                            n_jobs=1,random_state=4261)
    clf.fit(xarray(f.loc[full]),delta.reshape(len(delta),-1),sample_weight=1/cnt)
    return clf


def select(q,lmb,mu):
    u=np.round(utilities(q,lmb,mu),6)
    return u.argmax(1)


def matched_timeout(y):
    # Match the observed holding distribution relative to HARD. Calibrate solely on complete historical paths.
    good=np.isfinite(y[:,:,4]).all(1)
    cap=y[good,len(STOP_IDS):,4];ref=y[good,2,4]
    means=cap.mean(0);target=ref.mean()
    limits=np.array([.5,1.,2.,3.,5.,10.,20.,40.,60.,120.,240.,400.,539.5])
    dc=np.array([(cap<=q).mean(0) for q in limits]);dy=np.array([(ref<=q).mean() for q in limits])
    mat=np.vstack([dc,means/np.maximum(1.,target)]);v=np.r_[dy,1.]
    def err(w):return ((mat@w-v)**2).sum()+1e-7*np.dot(w,w)
    fit=minimize(err,np.ones(len(CAPS))/len(CAPS),bounds=[(0.,1.)]*len(CAPS),
        constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],method="SLSQP",options={"ftol":1e-12,"maxiter":600})
    if not fit.success:raise ValueError("Cannot match holding control: "+fit.message)
    w=fit.x.clip(0);w/=w.sum()
    return w,dict(complete=int(good.sum()),fast_mean_seconds=target,timeout_mean_seconds=means@w,raw_cdf_max_gap=float(abs(dc@w-dy).max()))


def run(study,out):
    dates=sorted(d.name for d in (study/"days").iterdir() if d.is_dir());pre=[d for d in dates if d<"2026-03-01"];post=[d for d in dates if d>="2026-03-01"]
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),data=sha256(study/"receipt.json"),pre=pre,post=post,
        caps=CAPS.tolist(),arms=NAMES,preferences=GRID,target="net - lambda * absolute peak giveback - mu * absolute MAE in USD/oz",
        scope="new risk-preference diagnosis on already familiar March and April; all positions use the identical near return-confirmed entry",
        controls="One deterministic row-hash randomized time cap chosen on pre-March duration CDF, plus analytical policy expectation on matched support",
        roles="Learned paired differential vs best fixed training utility; three chronological folds select fixed or trees at each preassigned risk preference."))
    f,y=prepare(study,pre,True);idx=np.arange(len(f));records=[]
    full=np.isfinite(y[:,:,1:4]).all((1,2))
    for a,b in FOLDS:
        train=f.date.lt(a).to_numpy();val=(f.date.ge(a)&f.date.lt(b)).to_numpy();v=idx[val]
        for leaves in [0,8,24,64]:
            if leaves:
                m=model(f[train],y[train],leaves);q=m.predict(xarray(f[val])).reshape(len(v),len(NAMES),3)
            else:
                ti=train&full;vals=y[ti,:,1:4]-y[ti,:1,1:4]
                avg=pd.DataFrame(vals.reshape(len(vals),-1)).groupby(f.date[ti].to_numpy()).mean().mean().to_numpy().reshape(len(NAMES),3)
                q=np.broadcast_to(avg,(len(v),len(NAMES),3))
            for l,u in GRID:
                act=select(q,l,u);pay=utilities(y[v,act,1:4],l,u)-utilities(y[v,0,1:4],l,u)
                d=pd.DataFrame(dict(date=f.date.iloc[v].to_numpy(),pay=pay)).groupby("date",as_index=False).pay.sum()
                records.append(d.assign(lmb=l,mu=u,leaves=leaves))
    scores=pd.concat(records).groupby(["lmb","mu","leaves"],as_index=False).pay.agg(["mean","sem","sum"]).reset_index(drop=True)
    scores["score"]=scores["mean"]-scores["sem"];scores.to_csv(out/"training_preferences.csv",index=False)
    w,match=matched_timeout(y);pars={}
    for l,u in GRID:
        tab=scores[scores.lmb.eq(l)&scores.mu.eq(u)].sort_values(["score","leaves"],ascending=[False,True])
        best=tab.iloc[0];pars[f"{l:.2f}_{u:.2f}"]=int(best.leaves) if best.score>0 else -1
    write_json(out/"frozen.json",dict(learners=pars,cap_weights=w.tolist(),duration_calibration=match))
    # Prepare decision-time snapshots only before projecting delayed exits.
    test,_=prepare(study,post,False);n=len(test);acts={"hard":np.zeros(n,int),"fast":np.full(n,2)}
    rng=np.random.default_rng(6179);acts["time_control"]=rng.choice(len(CAPS),n,p=w)+len(STOP_IDS)
    vals=y[full,:,1:4]-y[full,:1,1:4]
    mean=pd.DataFrame(vals.reshape(len(vals),-1)).groupby(f.date[full].to_numpy()).mean().mean().to_numpy().reshape(len(NAMES),3)
    heads={}
    for l,u in GRID:
        key=f"{l:.2f}_{u:.2f}";leaves=pars[key];constant=select(mean[None,:,:],l,u)[0]
        acts["fixed_"+key]=np.full(n,constant)
        if leaves<0:acts["best_"+key]=np.zeros(n,int)
        elif leaves==0:acts["best_"+key]=np.full(n,constant)
        else:
            if leaves not in heads:heads[leaves]=model(f,y,leaves).predict(xarray(test)).reshape(n,len(NAMES),3)
            acts["best_"+key]=select(heads[leaves],l,u)
    decisions=pd.DataFrame(acts);decisions.insert(0,"entry_id",test.entry_id.to_numpy());decisions.insert(0,"date",test.date.to_numpy())
    decisions.to_parquet(out/"choices.parquet",index=False)
    write_json(out/"seal.json",dict(frozen=sha256(out/"frozen.json"),choices=sha256(out/"choices.parquet"),features=XCOL))
    test2,yt=prepare(study,post,True)
    if not test.entry_id.equals(test2.entry_id):raise ValueError("Common entry set changed")
    complete=np.isfinite(yt[:,:,1:]).all((1,2));sample=idx=np.arange(len(test))
    summary=[];bootstrap=[];daily=[]
    digest=sha256(out/"choices.parquet");locked=pd.read_parquet(out/"choices.parquet");assert digest==json.loads((out/"seal.json").read_text())["choices"]
    for role in [*acts,"time_control_expected"]:
        if role=="time_control_expected":
            chosen=np.average(yt[:,len(STOP_IDS):,1:],axis=1,weights=w)
        else:
            chosen=yt[sample,locked[role].to_numpy(),1:]
        v=chosen[complete];h=yt[complete,0,1:];df=pd.DataFrame(v,columns=METRICS);ref=pd.DataFrame(h,columns=METRICS)
        df["strict"]=(v[:,0]>=.5*test.loc[complete,"risk_unit"].to_numpy()-1e-7)&(v[:,1]<=.75*test.loc[complete,"risk_unit"].to_numpy()+1e-7)&(v[:,2]<=test.loc[complete,"risk_unit"].to_numpy()+1e-7)
        df["favorable"]=(v[:,0]>1e-7)&(v[:,1]<=1.5*test.loc[complete,"risk_unit"].to_numpy()+1e-7)&(v[:,2]<=2*test.loc[complete,"risk_unit"].to_numpy()+1e-7)
        if role=="time_control_expected":
            r=test.loc[complete,"risk_unit"].to_numpy()[:,None];vy=yt[complete,len(STOP_IDS):,1:]
            df["strict"]=np.average((vy[:,:,0]>=.5*r-1e-7)&(vy[:,:,1]<=.75*r+1e-7)&(vy[:,:,2]<=r+1e-7),axis=1,weights=w)
            df["favorable"]=np.average((vy[:,:,0]>1e-7)&(vy[:,:,1]<=1.5*r+1e-7)&(vy[:,:,2]<=2*r+1e-7),axis=1,weights=w)
        for c in METRICS:df["d_"+c]=df[c]-ref[c]
        df["date"]=test.date.to_numpy()[complete];d=df.groupby("date").sum(numeric_only=True);daily.append(d.reset_index().assign(role=role))
        delta=d.d_net.to_numpy();protect=-d.d_giveback.to_numpy()
        random=np.random.default_rng(73).integers(0,len(d),(6000,len(d)))
        diff=delta[random].sum(1);saved=protect[random].sum(1);ratio=np.divide(-diff,saved,out=np.full(len(diff),np.nan),where=saved>1e-9)
        q=np.quantile(diff,[.025,.975]);rq=np.nanquantile(ratio,[.025,.975]) if np.isfinite(ratio).any() else [np.nan]*2
        summary.append(dict(role=role,filled=len(test),complete_all=complete.sum(),unknown_any=(~complete).sum(),known_own=np.isfinite(chosen[:,0]).sum(),
            observed_net=np.nansum(chosen[:,0]),common_net=v[:,0].sum(),mae=v[:,1].mean(),giveback=v[:,2].mean(),mean_seconds=v[:,3].mean(),
            strict_fraction=df.strict.mean(),favorable_fraction=df.favorable.mean(),cash_delta=d.d_net.sum(),cash_low=q[0],cash_high=q[1],
            protected_giveback=protect.sum(),price_per_protected_dollar=-delta.sum()/protect.sum() if protect.sum()>1e-9 else np.nan,
            price_low=rq[0],price_high=rq[1],positive_denominator_bootstrap=float((saved>0).mean())))
    pd.DataFrame(summary).to_csv(out/"frontier.csv",index=False);pd.concat(daily).to_csv(out/"daily.csv",index=False)
    write_json(out/"receipt.json",dict(choices=digest,dates=len(post),matrix=sha256(out/"frontier.csv"),risk_adjusted_metrics="lambda/mu are risk prices, not financial credentials",
        group="conditional on return being filled; all-role common-closure metrics; account sums known to each policy also reported"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.study,a.out)
