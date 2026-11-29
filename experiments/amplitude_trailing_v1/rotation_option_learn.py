"""Cross-fit the selective future client by month, then learn and test per-contact target choice."""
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
from .rotation_data import CFG,HERE,NS
from . import rotation_play as p
from . import rotation_learn as fixed
from . import rotation_option as opt

SPEC=json.loads((HERE/"rotation_option.json").read_text())
BLANK=np.zeros((5,p.P))
FULL=("cash",0.,False,-1)
FIRST=("first_only",0.,True,-1)
PLAYERS=[(name,th,m,-1) for m in (False,True) for name in SPEC["rules"] for th in SPEC["thresholds"]]


def key(spec):
    return f"{'mandatory' if spec[2] else 'full'}_{spec[0]}_{spec[1]:.2f}_{spec[3]}"


def ridge(x,y,weights,ok):
    if not ok.any(): return np.zeros(p.P)
    model=Ridge(alpha=fixed.SET["ridge"],fit_intercept=True,solver="lsqr",tol=.0001)
    clip=fixed.SET["clip_target_r"]
    model.fit(x[ok],np.clip(y[ok],-clip,clip),sample_weight=weights[ok])
    out=model.coef_.copy();out[-1]+=model.intercept_
    return out


def earlier_teachers(games):
    panels={tp:fixed.collected(games,tp) for tp in p.TEMPLATES}
    months=sorted(set(g.day[:7] for g in games if g.day>="2025-11-01"))+["2026-03"]
    out={}
    for month in months:
        cut=int((month+"-01").replace("-",""))
        teacher=np.zeros((5,p.P))
        for ti,tp in enumerate(p.TEMPLATES):
            x,y,w,d=panels[tp]
            ok=(d<cut)&np.isfinite(y[:,2])
            teacher[ti+3]=ridge(x,y[:,2],w[:,2],ok)
        out[month]=teacher
    return out


def single(game,spec,model,teacher,cost="base",collect=False,trace=False):
    m,t,mandatory,restrict=spec
    ci=p.COSTS.index(cost)
    return opt.play(game.st,game.x,game.f,game.g,opt.METHOD[m],t,mandatory,restrict,model,teacher,
                    int(game.origin//NS+113*game.gid),CFG["fee"] if not ci else CFG["stress_fee"],ci,collect,trace)


def targets_panel(games,teachers):
    cs=[];ys=[];ws=[];ds=[]
    for g in games:
        mo=g.day[:7]
        if mo not in teachers: continue
        teacher=teachers[mo]
        for method in ("always_center","always_far","coin","teacher"):
            _,_,codes,labels=single(g,(method,0.,False,-1),teacher,teacher,collect=True)
            if not len(labels): continue
            counts=np.isfinite(labels).sum(axis=0)
            cs.append(codes);ys.append(labels)
            ws.append(np.repeat((8./np.maximum(counts,1))[None,:],len(codes),axis=0))
            ds.append(np.full(len(codes),int(g.day.replace("-","")),np.int32))
    code=np.vstack(cs)
    n,k=code.shape
    ind=np.column_stack([code,np.full(n,p.P-1,np.int32)]).ravel()
    x=csr_matrix((np.ones(len(ind)),ind,np.arange(0,len(ind)+1,k+1,dtype=np.int64)),shape=(n,p.P))
    return x,np.vstack(ys),np.vstack(ws),np.concatenate(ds)


def fit(panel,end):
    x,y,w,days=panel
    cut=int(end.replace("-",""))
    return np.vstack([ridge(x,y[:,j],w[:,j],(days<cut)&np.isfinite(y[:,j])) for j in range(5)])


def simulate(games,spec,model,teacher,cost,role,trace=False):
    accounts=[];traces=[]
    for g in games:
        result,tr,_,_=single(g,spec,model,teacher,cost,trace=trace)
        row=dict(zip(p.OUTPUT,result))
        row.update(date=g.day,world=g.world,gid=g.gid,minutes=int(g.g[0]),budget=int(g.g[1]),
                   risk=g.g[4],eligible=bool(g.g[10]),support_complete=bool(g.g[3]>=g.g[2]),
                   cost=cost,role=role,arm=key(spec))
        accounts.append(row)
        if trace and len(tr):
            a=pd.DataFrame(tr,columns=opt.TRACE)
            a["date"]=g.day;a["gid"]=g.gid;a["origin_ns"]=g.origin;a["world"]=g.world;a["cost"]=cost;a["role"]=role
            traces.append(a)
    return pd.DataFrame(accounts),pd.concat(traces,ignore_index=True) if traces else pd.DataFrame()


def train(args):
    base,out,world,dev=args
    dest=fixed.world_dir(out,world)
    if (dest/"frozen.json").exists():
        r=json.loads((dest/"frozen.json").read_text())
        if all(sha256(dest/f)==v for f,v in r["files"].items()): return r
        raise ValueError("Invalid option freeze checkpoint")
    with threadpool_limits(limits=1):
        games=p.read_dates(base,dev,world)
        teachers=earlier_teachers(games)
        panel=targets_panel(games,teachers)
        validation=[]
        for month in SPEC["months"]:
            model=fit(panel,month+"-01");group=[g for g in games if g.day.startswith(month)]
            for spec in [FULL,FIRST]+PLAYERS:
                d,_=simulate(group,spec,model,teachers[month],"base",key(spec))
                validation.append(dict(month=month,arm=key(spec),**fixed.validation_metric(d)))
        folds=pd.DataFrame(validation)
        folds.to_csv(dest/"folds.csv",index=False)
        means=folds.groupby("arm").score.mean().to_dict()
        policies={}
        for mandatory,fallback in ((False,FULL),(True,FIRST)):
            role="mandatory" if mandatory else "full"
            pool=[s for s in PLAYERS if s[2]==mandatory]
            policies[role]=max([fallback]+pool,key=lambda s:means[key(s)])
            policies[role+"_active_probe"]=max(pool,key=lambda s:means[key(s)])
        np.savez_compressed(dest/"weights.npz",model=fit(panel,"2026-03-01"),teacher=teachers["2026-03"])
        teacher_provenance={m:dict(through=max(d for d in dev if d<m+"-01"),
                                   eligible_dates=sum(d<m+"-01" for d in dev)) for m in teachers}
        r=dict(world=world,policies=policies,development_dates=dev,teachers=teacher_provenance,
               training_targets=[int(v) for v in np.isfinite(panel[1]).sum(axis=0)],
               files={f:sha256(dest/f) for f in ("folds.csv","weights.npz")})
        write_json(dest/"frozen.json",r)
        return r


def eval_world(args):
    base,out,world,ev=args
    dest=fixed.world_dir(out,world)
    if (dest/"evaluated.json").exists():
        r=json.loads((dest/"evaluated.json").read_text())
        if all(sha256(dest/f)==v for f,v in r["files"].items()): return r
        raise ValueError("Invalid scored checkpoint")
    with threadpool_limits(limits=1):
        games=p.read_dates(base,ev,world)
        fr=json.loads((dest/"frozen.json").read_text())
        ds=np.load(dest/"weights.npz")
        model=ds["model"];teacher=ds["teacher"]
        specs={k:tuple(v) for k,v in fr["policies"].items()}
        for role in list(specs):
            s=specs[role]
            if s[0] in ("value","patient"):
                specs[role+"_no_retire"]=("no_retire",*s[1:])
                specs[role+"_center_only"]=(*s[:3],0)
                specs[role+"_far_only"]=(*s[:3],1)
        specs.update(cash=FULL,first_center=FIRST,always_center=("always_center",0.,False,-1),
                     always_far=("always_far",0.,False,-1),teacher=("teacher",0.,False,-1),
                     mandatory_teacher=("teacher",0.,True,-1))
        real=fixed.world_dir(out,"real")
        transfer=json.loads((real/"frozen.json").read_text())
        rd=np.load(real/"weights.npz")
        for role,s in transfer["policies"].items():
            specs["real_transfer_"+role]=tuple(s)
        all_a=[];all_t=[];all_h=[]
        for cost in p.COSTS:
            ci=p.COSTS.index(cost);cache={}
            for r,s in specs.items():
                donor=r.startswith("real_transfer")
                tr=world=="real" and not donor
                k=(s,donor,tr)
                if k not in cache:
                    cm,ct=(rd["model"],rd["teacher"]) if donor else (model,teacher)
                    if s[0]=="teacher": cm=ct
                    cache[k]=simulate(games,s,cm,ct,cost,r,tr)
                a,t=cache[k]
                all_a.append(a.assign(role=r))
                if tr and not t.empty: all_t.append(t.assign(role=r))
            for g in games:
                v,count=opt.joint_ceiling(g.st,g.f,g.g,ci)
                all_h.append(dict(date=g.day,world=world,gid=g.gid,minutes=int(g.g[0]),budget=int(g.g[1]),
                                  eligible=bool(g.g[10]),full_tape=bool(g.g[3]>=g.g[2]),cost=cost,
                                  peak_hindsight_net=v,positive_intervals=count))
        pd.concat(all_a,ignore_index=True).to_parquet(dest/"accounts.parquet",index=False,compression="zstd")
        pd.DataFrame(all_h).to_parquet(dest/"joint_ceiling.parquet",index=False,compression="zstd")
        files=["accounts.parquet","joint_ceiling.parquet"]
        if all_t:
            pd.concat(all_t,ignore_index=True).to_parquet(dest/"decisions.parquet",index=False,compression="zstd")
            files.append("decisions.parquet")
        r=dict(world=world,dates=ev,files={f:sha256(dest/f) for f in files},frozen=sha256(dest/"frozen.json"))
        write_json(dest/"evaluated.json",r)
        return r


def run(base,out,workers):
    protocol=json.loads((base/"protocol.json").read_text());dates=protocol["dates"]
    dev=[d for d in dates if d<"2026-03-01"];ev=[d for d in dates if "2026-03-01"<=d<"2026-05-01"]
    worlds=["real"]+[f"b{b:03d}_s{s:03d}" for b in CFG["null_blocks"] for s in CFG["seeds"]]
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(config=SPEC,dataset=sha256(base/"receipt.json"),dev=dev,evaluation=ev,worlds=worlds,
              source={f:sha256(HERE/f) for f in ("rotation_option.py","rotation_option_learn.py","rotation_option.json",
                                                 "rotation_play.py","rotation_learn.py","rotation_learn.json")})
    protocol_out=out/"protocol.json"
    if protocol_out.exists() and json.loads(protocol_out.read_text())!=meta: raise ValueError("Different option run")
    write_json(protocol_out,meta)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        froze=[]
        for r in pool.map(train,[(base,out,w,dev) for w in worlds],chunksize=1):
            froze.append(dict(world=r["world"],hash=sha256(fixed.world_dir(out,r["world"])/"frozen.json")))
            print("option frozen",r["world"],r["policies"],flush=True)
        write_json(out/"all_frozen.json",dict(protocol=sha256(protocol_out),models=froze))
        scored=[]
        for r in pool.map(eval_world,[(base,out,w,ev) for w in worlds],chunksize=1):
            scored.append(r);print("option score",r["world"],flush=True)
    write_json(out/"receipt.json",dict(status="COMPLETE",seal=sha256(out/"all_frozen.json"),worlds=scored))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--workers",type=int,default=1,choices=(1,2));args=a.parse_args()
    run(args.base,args.out,args.workers)
