"""Fit actions before March and replay each frozen client's own path in fresh calendar slots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import write_json
from .rotation_data import CFG, HERE, NS
from . import rotation_play as p

SET=json.loads((HERE/"rotation_learn.json").read_text())
BLANK=np.zeros((3,p.P))
FULL=("cash","center",0.,False)
FIRST=("first_only","center",0.,True)
TACTICS=[(method,template,float(th),mandatory) for mandatory in (False,True)
         for method in SET["candidate_methods"] for template in p.TEMPLATES for th in SET["threshold_r"]]


def identity(spec):
    method,template,th,mandatory=spec
    return f"{'mandatory' if mandatory else 'full'}_{template}_{method}_{th:.2f}"


def account(game,spec,models,cost,collect=False,trace=False):
    method,template,th,mandatory=spec
    ti=p.TEMPLATES.index(template); ci=p.COSTS.index(cost)
    model=models.get(template,BLANK)
    return p.replay(game.st,game.x,game.f[ti*2+ci],game.g,p.POLICIES[method],th,mandatory,
                    model,int(game.origin//NS+113*game.gid),CFG["fee"] if ci==0 else CFG["stress_fee"],collect,trace)


def collected(games,template):
    rows=[];targets=[];weights=[];days=[]
    for g in games:
        for collector in SET["collector"]:
            _,_,codes,y=account(g,(collector,template,0.,False),{},"base",collect=True)
            if not len(y):
                continue
            rows.append(codes)
            targets.append(y)
            counts=np.isfinite(y).sum(axis=0)
            weights.append(np.repeat((8./np.maximum(counts,1))[None,:],len(codes),axis=0))
            days.append(np.full(len(codes),int(g.day.replace("-","")),dtype=np.int32))
    codes=np.concatenate(rows)
    n,features=codes.shape
    ind=np.column_stack([codes,np.full(n,p.P-1,np.int32)]).ravel()
    v=np.ones(len(ind))
    x=csr_matrix((v,ind,np.arange(0,len(ind)+1,features+1,dtype=np.int64)),shape=(n,p.P))
    return x,np.vstack(targets),np.vstack(weights),np.concatenate(days)


def fit(matrix,cut):
    x,y,w,days=matrix
    mask=days<int(cut.replace("-",""))
    result=np.zeros((3,p.P))
    for j in range(3):
        ok=mask&np.isfinite(y[:,j])
        if not ok.any():
            continue
        bound=SET["clip_target_r"]
        model=Ridge(alpha=SET["ridge"],fit_intercept=True,solver="lsqr",tol=.0001)
        model.fit(x[ok],np.clip(y[ok,j],-bound,bound),sample_weight=w[ok,j])
        result[j]=model.coef_
        result[j,-1]+=model.intercept_
    return result


def simulate(games,spec,models,cost,trace=False,label=None):
    outcomes=[];traces=[]
    for g in games:
        result,tr,_,_=account(g,spec,models,cost,trace=trace)
        row=dict(zip(p.OUTPUT,result))
        row.update(date=g.day,world=g.world,gid=g.gid,minutes=int(g.g[0]),budget=int(g.g[1]),
                   risk=g.g[4],eligible=bool(g.g[10]),support_complete=bool(g.g[3]>=g.g[2]),
                   cost=cost,arm=identity(spec),role=label or identity(spec),template=spec[1])
        outcomes.append(row)
        if len(tr) and trace:
            a=pd.DataFrame(tr,columns=p.TRACE)
            a.insert(0,"date",g.day);a.insert(1,"gid",g.gid)
            a["world"]=g.world; a["cost"]=cost;a["role"]=row["role"];a["template"]=spec[1]
            a["origin_ns"]=g.origin
            traces.append(a)
    return pd.DataFrame(outcomes),pd.concat(traces,ignore_index=True) if traces else pd.DataFrame()


def validation_metric(out):
    known=out.known.astype(bool)
    penalized=out.banked_net-np.where(known,0.,out.risk)
    byday=pd.DataFrame({"date":out.date,"v":penalized}).groupby("date").v.mean()
    return dict(score=float(byday.mean()),known_sum=float(out.loc[known,"banked_net"].sum()),
                scheduled=len(out),unknown=int((~known).sum()),fills=int(out.fills.sum()),
                later_fills=int((out.fills-1).clip(lower=0).sum()),in_profit=int((out.banked_net[known]>0).sum()),
                median_dd=float(out.drawdown[known].median()))


def choose(val,mandatory,active):
    candidates=[s for s in TACTICS if s[-1]==mandatory]
    if not active:
        candidates=[FIRST if mandatory else FULL]+candidates
    # Ties retain earliest listed choice, so the zero-cost passive arm wins an identical score.
    means=val.groupby("arm").score.mean().to_dict()
    return max(candidates,key=lambda s:means[identity(s)])


def world_dir(out,world):
    folder=out/"worlds"/world
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def freeze_one(args):
    base,out,world,dev=args
    folder=world_dir(out,world)
    if (folder/"frozen.json").is_file():
        r=json.loads((folder/"frozen.json").read_text())
        if all(sha256(folder/f)==h for f,h in r["files"].items()):
            return r
        raise ValueError("Frozen model checkpoint damaged")
    with threadpool_limits(limits=1):
        games=p.read_dates(base,dev,world)
        data={tp:collected(games,tp) for tp in p.TEMPLATES}
        rows=[]
        all_specs=[FULL,FIRST]+TACTICS
        for month in SET["validation_months"]:
            start=month+"-01"
            model={tp:fit(x,start) for tp,x in data.items()}
            fold=[g for g in games if g.day.startswith(month)]
            for spec in all_specs:
                summary,_=simulate(fold,spec,model,"base")
                rows.append(dict(month=month,arm=identity(spec),**validation_metric(summary)))
        val=pd.DataFrame(rows)
        val.to_csv(folder/"development_folds.csv",index=False)
        policies={}
        for mandatory in (False,True):
            family="mandatory" if mandatory else "full"
            policies[family]=choose(val,mandatory,False)
            policies[family+"_active_probe"]=choose(val,mandatory,True)
        weights={tp:fit(x,SET["development_before"]) for tp,x in data.items()}
        np.savez_compressed(folder/"weights.npz",**weights)
        r=dict(world=world,policies=policies,training_dates=dev,feature_names=p.FEATURES,train_examples={
            tp:dict(rows=m[0].shape[0],finite_y=[int(v) for v in np.isfinite(m[1]).sum(axis=0)]) for tp,m in data.items()},
            files={name:sha256(folder/name) for name in ("development_folds.csv","weights.npz")})
        write_json(folder/"frozen.json",r)
        return r


def bounds(games):
    rows=[]
    for g in games:
        for ti,template in enumerate(p.TEMPLATES):
            for ci,cost in enumerate(p.COSTS):
                f=g.f[ti*2+ci]
                ceiling,positive,admitted=p.hindsight(g.st,f,g.g)
                raw=int((g.st[:,2]>=0).sum())
                admitted_signals=int(((g.st[:,2]>=0)&(g.st[:,5]==1)).sum())
                rows.append(dict(date=g.day,world=g.world,gid=g.gid,minutes=int(g.g[0]),budget=int(g.g[1]),
                                 eligible=bool(g.g[10]),support_complete=bool(g.g[3]>=g.g[2]),
                                 template=template,cost=cost,signal_count=raw,admitted=admitted_signals,
                                 resolved_candidates=admitted,feasible_hindsight_net=ceiling,
                                 feasible_positive_count=positive))
    return pd.DataFrame(rows)


def evaluate_one(args):
    base,out,world,ev=args
    folder=world_dir(out,world)
    if (folder/"evaluated.json").is_file():
        rec=json.loads((folder/"evaluated.json").read_text())
        if all(sha256(folder/f)==h for f,h in rec["files"].items()):
            return rec
        raise ValueError("Damaged score checkpoint")
    if min(ev)<SET["development_before"] or max(ev)>=SET["evaluated_before"]:
        raise ValueError("Unexpected eval dates")
    with threadpool_limits(limits=1):
        fr=json.loads((folder/"frozen.json").read_text())
        ds=np.load(folder/"weights.npz")
        models={tp:ds[tp] for tp in p.TEMPLATES}
        games=p.read_dates(base,ev,world)
        specs={role:tuple(spec) for role,spec in fr["policies"].items()}
        # Difference from disabled retirement measures actual effects of continuing after a would-be STOP.
        # Score a mandatory first leg with the chosen exit template on exactly the same account.
        for role in list(specs):
            spec=specs[role]
            if spec[0] in ("value","selective"):
                specs[role+"_no_retire"]=(spec[0]+"_no_retire",*spec[1:])
            if role.startswith("mandatory"):
                specs[role+"_first_only"]=("first_only",spec[1],0.,True)
        for template in p.TEMPLATES:
            for method in SET["controls"]:
                specs["control_"+template+"_"+method]=(method,template,0.,False)
        real_frozen=json.loads((world_dir(out,"real")/"frozen.json").read_text())
        rd=np.load(world_dir(out,"real")/"weights.npz")
        real_models={tp:rd[tp] for tp in p.TEMPLATES}
        for role,spec in real_frozen["policies"].items():
            specs["real_transfer_"+role]=tuple(spec)
        all_out=[];all_tr=[]
        cache={}
        for cost in p.COSTS:
            for role,spec in specs.items():
                transfer=role.startswith("real_transfer")
                do_trace=world=="real" and not transfer
                key=(cost,spec,transfer,do_trace)
                if key not in cache:
                    cache[key]=simulate(games,spec,real_models if transfer else models,cost,trace=do_trace,label=role)
                frame,ts=cache[key]
                all_out.append(frame.assign(role=role))
                if do_trace and not ts.empty:
                    all_tr.append(ts.assign(role=role))
        df=pd.concat(all_out,ignore_index=True)
        df.to_parquet(folder/"evaluation_accounts.parquet",index=False,compression="zstd")
        bounds(games).to_parquet(folder/"evaluation_ceiling.parquet",index=False,compression="zstd")
        files=["evaluation_accounts.parquet","evaluation_ceiling.parquet"]
        if all_tr:
            pd.concat(all_tr,ignore_index=True).to_parquet(folder/"evaluation_decisions.parquet",index=False,compression="zstd")
            files.append("evaluation_decisions.parquet")
        r=dict(world=world,dates=ev,frozen_hash=sha256(folder/"frozen.json"),files={f:sha256(folder/f) for f in files})
        write_json(folder/"evaluated.json",r)
        return r


def run(base,out,workers):
    protocol=json.loads((base/"protocol.json").read_text())
    dates=protocol["dates"]
    dev=[d for d in dates if d<SET["development_before"]]
    ev=[d for d in dates if SET["development_before"]<=d<SET["evaluated_before"]]
    worlds=["real"]+[f"b{b:03d}_s{s:03d}" for b in CFG["null_blocks"] for s in CFG["seeds"]]
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(freeze_config=SET,source=sha256(base/"receipt.json"),worlds=worlds,dev=dev,evaluation=ev,
              code={f:sha256(HERE/f) for f in ("rotation_play.py","rotation_learn.py","rotation_learn.json")})
    protocol_out=out/"protocol.json"
    if protocol_out.exists() and json.loads(protocol_out.read_text())!=meta:
        raise ValueError("Changed frozen evaluation identity")
    write_json(protocol_out,meta)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items=[]
        for rec in pool.map(freeze_one,[(base,out,w,dev) for w in worlds],chunksize=1):
            items.append(dict(world=rec["world"],hash=sha256(world_dir(out,rec["world"])/"frozen.json")))
            print("frozen",rec["world"],rec["policies"],flush=True)
        write_json(out/"all_frozen.json",dict(provenance=sha256(protocol_out),files=items))
        results=[]
        for rec in pool.map(evaluate_one,[(base,out,w,ev) for w in worlds],chunksize=1):
            results.append(rec)
            print("scored",rec["world"],flush=True)
    write_json(out/"receipt.json",dict(status="COMPLETE",seal=sha256(out/"all_frozen.json"),worlds=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path);parser.add_argument("out",type=Path)
    parser.add_argument("--workers",default=1,type=int,choices=(1,2))
    args=parser.parse_args()
    run(args.base,args.out,args.workers)
