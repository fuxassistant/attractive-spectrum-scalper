"""Chronologically trained continuation value for choosing when to start a range game within a capital slot."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from . import corridor_learning as cl
from .build import sha256, write_json

ARM_IDS=np.array([j for j,(scale,angle,tactic,side) in enumerate(cl.INDEX) if scale==1 and tactic in (0,1,3) and side in (0,2)])
ARMS=cl.INDEX[ARM_IDS]
REP=("geometry","life","changes")
SPECS=[dict(rep=rep,depth=depth,objective=obj) for depth in [3,5] for obj in ["net","risk_net"] for rep in REP]
MARGINS=(0.,.05,.20)
H=5


def load(root,with_y):
    ds=sorted(json.loads((root/"complete.json").read_text()))
    blocks=[]
    for date in ds:
        with np.load(root/(date+".npz")) as f:
            t=f["time"];origin=np.arange(0,len(t)-7,8)
            ix=origin[:,None]+np.arange(H)
            b=dict(date=np.repeat(date,len(origin)),t=t[ix],x=f["x"][ix,1],edge=f["edges"][ix,1])
            if with_y:b["y"]=f["y"].reshape(len(t),len(cl.INDEX),-1)[ix][:,:,ARM_IDS]
        blocks.append(b)
    data={k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    return data


def features(data,ii,g,rep):
    x=data["x"][ii,g];edge=data["edge"][ii,g];time=data["t"][ii,g]
    cols=[x[:,:,[0,1,2,19,23]].reshape(len(ii),-1),np.full((len(ii),1),g/H)]
    if rep!="geometry":
        cols.append(x[:,:,3:23].reshape(len(ii),-1))
        hh=pd.to_datetime(time,utc=True)
        for tz in ("Asia/Shanghai","Europe/London","America/New_York"):
            v=hh.tz_convert(tz);angle=(v.hour.to_numpy()+v.minute.to_numpy()/60)*np.pi/12
            cols.append(np.column_stack([np.sin(angle),np.cos(angle)]))
    if rep=="changes":
        width=np.maximum(.50,x[:,:,0])
        for ago in [1,2,4]:
            p=max(0,g-ago)
            prior=data["x"][ii,p]
            cols.append((x[:,:,[0,1,2,5,6,11,15,17,18]]-prior[:,:,[0,1,2,5,6,11,15,17,18]]).reshape(len(ii),-1))
            cols.append(((edge-data["edge"][ii,p])/width[:,:,None]).reshape(len(ii),-1))
            cols.append(np.full((len(ii),1),g>=ago))
    return np.nan_to_num(np.column_stack(cols),nan=-1000.).astype("float32")


def allowed(data,idx,g):
    return np.isfinite(data["x"][idx,g][:,ARMS[:,1],0])


def regressor(x,y,date,depth):
    if len(y)<20 or np.std(y)<1e-9:return float(np.mean(y)) if len(y) else 0.
    _,inv,cnt=np.unique(date,return_inverse=True,return_counts=True)
    w=1./cnt[inv]
    m=CatBoostRegressor(iterations=95,depth=depth,learning_rate=.055,l2_leaf_reg=14,thread_count=1,
                        verbose=False,allow_writing_files=False,random_seed=7813)
    m.fit(x,y,sample_weight=w/w.mean())
    return m


def apply_reg(m,x):
    return np.full(len(x),m) if isinstance(m,float) else m.predict(x,thread_count=1)


def action_inputs(data,idx,g,spec):
    f=features(data,idx,g,spec["rep"]);n=len(idx);k=len(ARMS)
    return np.concatenate([np.broadcast_to(f[:,None,:],(n,k,f.shape[-1])),np.broadcast_to(ARMS[:,1:],(n,k,3))],axis=2)


def cash(data,idx,g,spec):
    y=data["y"][idx,g]
    if spec["objective"]=="net":return y[:,:,1]
    return y[:,:,1]-.15*np.nan_to_num(y[:,:,2])-.10*np.nan_to_num(y[:,:,3])


def fit_immediate(data,idx,spec):
    xx=[];yy=[];dd=[]
    for g in range(H):
        target=cash(data,idx,g,spec);mask=allowed(data,idx,g)&np.isfinite(target);i,a=np.where(mask)
        xx.append(action_inputs(data,idx,g,spec)[i,a]);yy.append(target[i,a]);dd.append(data["date"][idx][i])
    return regressor(np.vstack(xx),np.concatenate(yy),np.concatenate(dd),spec["depth"])


def immediate(model,data,idx,g,spec):
    x=action_inputs(data,idx,g,spec);mask=allowed(data,idx,g)
    out=np.full(mask.shape,-np.inf)
    if mask.any():out[mask]=apply_reg(model,x[mask])
    return np.round(out,7)


def fit_actor(data,idx,spec):
    dates=np.unique(data["date"][idx]);cut=dates[len(dates)//2]
    early=idx[data["date"][idx]<cut];late=idx[data["date"][idx]>=cut]
    early_head=fit_immediate(data,early,spec)
    head=fit_immediate(data,idx,spec)
    # Late-date continuation targets follow only the policy of the early-date donor.
    next_early=np.zeros(len(early));next_late=np.zeros(len(late));cont={}
    for g in reversed(range(H)):
        if g==H-1:
            donor_e=np.zeros(len(early));donor_l=np.zeros(len(late));cont[g]=0.
        else:
            eok=np.isfinite(next_early);lok=np.isfinite(next_late)
            ex=features(data,early,g,spec["rep"]);lx=features(data,late,g,spec["rep"])
            model=regressor(ex[eok],next_early[eok],data["date"][early][eok],spec["depth"])
            donor_e=apply_reg(model,ex);donor_l=apply_reg(model,lx)
            cont[g]=regressor(lx[lok],next_late[lok],data["date"][late][lok],spec["depth"])
        values=[]
        for ids,next_real,predict_wait in [(early,next_early,donor_e),(late,next_late,donor_l)]:
            q=immediate(early_head,data,ids,g,spec)
            arm=np.argmax(q,axis=1);qi=q[np.arange(len(ids)),arm]
            choose=qi>np.maximum(0.,predict_wait)
            later=np.where(predict_wait>0.,next_real,0.)
            values.append(np.where(choose,cash(data,ids,g,spec)[np.arange(len(ids)),arm],later))
        next_early,next_late=values
    return dict(model=head,continuation=cont,spec=spec)


def policy(actor,data,ids,margin,mode):
    stage=np.full(len(ids),-1,dtype=int);arm=np.full(len(ids),-1,dtype=int);alive=np.ones(len(ids),bool)
    spec=actor["spec"]
    for g in range(H):
        q=immediate(actor["model"],data,ids,g,spec);top=q.max(1);best=q.argmax(1)
        wait=apply_reg(actor["continuation"][g],features(data,ids,g,spec["rep"]))
        if mode in ("origin","forced_origin"):
            take=alive&(top>(-np.inf if mode=="forced_origin" else margin))
        elif mode=="forced":
            take=alive&(top>wait+margin) if g<H-1 else alive&np.isfinite(top)
        else:
            take=alive&(top>np.maximum(0.,wait)+margin)
        stage[take]=g;arm[take]=best[take];alive[take]=False
        if mode in ("origin","forced_origin"):break
        if mode=="free":alive[wait<=0]=False
    return stage,arm


def ledger(data,idx,stage,arm):
    g=np.maximum(stage,0);a=np.maximum(arm,0)
    y=data["y"][idx,g,a].copy();idle=stage<0;y[idle]=np.nan;y[idle,0]=4.;y[idle,1]=0.
    risk=np.maximum(.5,.25*data["x"][idx,g,ARMS[a,1],0])
    return pd.DataFrame(dict(date=data["date"][idx],origin=data["t"][idx,0],stage=stage,arm=arm,scheduled=1,
               orders=~idle,filled=np.isfinite(y[:,7]),complete=y[:,0]==1,unknown=y[:,0]==2,net=y[:,1],
               strict=(y[:,1]>=.50*risk-1e-7)&(y[:,2]<=.75*risk+1e-7)&(y[:,3]<=risk+1e-7),
               favorable=(y[:,1]>1e-7)&(y[:,2]<=1.5*risk+1e-7)&(y[:,3]<=2*risk+1e-7),money_if_unknown_minus_R=np.where(y[:,0]==2,-risk,y[:,1])))


def run(training,evaluation,out):
    out.mkdir(parents=True,exist_ok=False)
    code=Path(__file__)
    write_json(out/"protocol.json",dict(source=sha256(code),design=sha256(code.with_name("entry_timing_protocol.json")),train=sha256(training/"complete.json"),
        arms=ARM_IDS.tolist(),budgets=MARGINS,specs=SPECS))
    data=load(training,True);dates=data["date"]
    if max(dates)>="2026-03-01":raise ValueError("Invalid historical split")
    records=[]
    for trial,s in enumerate(SPECS):
        for lo,hi in cl.FOLDS:
            tr=np.flatnonzero(dates<lo);v=np.flatnonzero((dates>=lo)&(dates<hi))
            actor=fit_actor(data,tr,s)
            for role in ("free","forced","origin"):
                for margin in MARGINS:
                    frame=ledger(data,v,*policy(actor,data,v,margin,role))
                    day=frame.groupby("date").agg(net=("net","sum"),submitted=("orders","sum"),fills=("complete","sum"))
                    records.append(day.reset_index().assign(trial=trial,margin=margin,role=role))
        print("entry timing",trial,flush=True)
    rows=pd.concat(records);rows.to_csv(out/"validation.csv",index=False)
    table=rows.groupby(["trial","margin","role"],as_index=False).agg(avg=("net","mean"),se=("net","sem"),fills=("fills","sum"),total=("net","sum"),
               fill_dates=("fills",lambda v:(v>0).sum()))
    table["score"]=table.avg-table.se
    table=table.sort_values(["score","trial","margin"],ascending=[False,True,False]);table.to_csv(out/"ranking.csv",index=False)
    selected={}
    for role,training_role in [("free","free"),("relaxed","free"),("forced","forced"),("origin","origin")]:
        q=table[table.role.eq(training_role)]
        if role=="relaxed":q=q[q.fills.ge(20)&q.fill_dates.ge(8)]
        if len(q):
            v=q.iloc[0]
            if role=="free" and v.score<=0:continue
            selected[role]={"trial":int(v.trial),"margin":v.margin,"mode":training_role}
    selected["same_forced_at_origin"]={**selected["forced"],"mode":"forced_origin"}
    models={v["trial"]:fit_actor(data,np.arange(len(dates)),SPECS[v["trial"]]) for v in {w["trial"]:w for w in selected.values()}.values()}
    joblib.dump(models,out/"models.joblib",compress=3)
    write_json(out/"frozen.json",dict(candidates=selected,free_fallback="WAIT",model=sha256(out/"models.joblib"),ranking=sha256(out/"ranking.csv")))
    test=load(evaluation,False);ix=np.arange(len(test["date"]));n=len(ix)
    decisions={"wait":(np.full(n,-1),np.full(n,-1)),"free":(np.full(n,-1),np.full(n,-1))}
    for role,v in selected.items():
        decisions[role]=policy(models[v["trial"]],test,ix,v["margin"],v["mode"])
    mechanical=int(np.flatnonzero((ARMS[:,1]==0)&(ARMS[:,2]==1)&(ARMS[:,3]==0))[0])
    for g in range(H):
        good=allowed(test,ix,g)[:,mechanical];decisions[f"fixed_{3*g}m"]=(np.where(good,g,-1),np.where(good,mechanical,-1))
    lock=pd.concat([pd.DataFrame(dict(date=test["date"],origin=test["t"][:,0],role=k,stage=g,arm=a)) for k,(g,a) in decisions.items()])
    lock.to_parquet(out/"actions.parquet",index=False)
    write_json(out/"seal.json",dict(choices=sha256(out/"actions.parquet"),models=sha256(out/"frozen.json"),test_source=sha256(evaluation/"complete.json"),
                                    fields=["time","x","edges"],labels=[]))
    cashdata=load(evaluation,True);frames=[]
    for k,q in pd.read_parquet(out/"actions.parquet").groupby("role",sort=False):
        if not np.array_equal(q.origin,cashdata["t"][:,0]):raise ValueError("Changed time keys")
        frames.append(ledger(cashdata,ix,q.stage.to_numpy(),q.arm.to_numpy()).assign(role=k))
    raw=pd.concat(frames);raw.to_parquet(out/"ledger.parquet",index=False)
    fields=["scheduled","orders","filled","complete","unknown","net","strict","favorable","money_if_unknown_minus_R"]
    d=raw.groupby(["role","date"],as_index=False)[fields].sum();d.to_csv(out/"daily.csv",index=False)
    d.groupby("role")[fields].sum().to_csv(out/"summary.csv")
    raw.groupby(["role","stage"])[fields].sum().to_csv(out/"stage_summary.csv")
    allcash=cashdata["y"][:,:,:,1];uncertain=(cashdata["y"][:,:,:,0]==2).any((1,2));known=~uncertain
    best=np.maximum(0.,np.nanmax(allcash[known],axis=(1,2)));first=np.maximum(0.,np.nanmax(allcash[known,0],axis=1))
    write_json(out/"receipt.json",dict(sealed=sha256(out/"seal.json"),summary=sha256(out/"summary.csv"),slots=len(ix),trials=len(SPECS),
               complete_opportunity_sets=int(known.sum()),oracle_with_timing=float(best.sum()),oracle_origin=float(first.sum()),
               extra_win_at_later_clock=int(((first<=0)&(best>0)).sum())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["training","evaluation","out"]:p.add_argument(k,type=Path)
    a=p.parse_args();run(a.training,a.evaluation,a.out)
