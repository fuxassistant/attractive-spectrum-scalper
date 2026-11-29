"""Search short readable amplitude policies under day support, censoring, and execution costs."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from . import corridor_learning as cl
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

# Keep both wall assumptions, four actual tactics and nearest/first confirmed.
ARMS=np.flatnonzero((cl.INDEX[:,0]==1)&np.isin(cl.INDEX[:,2],[0,1,3,6])&np.isin(cl.INDEX[:,3],[0,2]))
PREDICATES=[
    ("width/spread >= 8","ratio",8),("width/spread >= 16","ratio",16),("one completed cycle","cycle",1),
    ("both walls visited","both",1),("at least 3 center crossings","cross",3),
    ("outside fraction >= 0.4","outside",.4),("price near an edge","edge",.35),
    ("range shrank >= 0.25W","compress",.25),("range expanded >= 0.25W","expand",.25),
    ("asymmetric migration >= 0.35W","asym",.35),("recent ATR >= 1.2 times formation","atr",1.2),
    ("directed path efficiency >= 0.20","eff",.20),("inclined drift >= 0.6W","slope",.60),
    ("flat and inclined nearest walls disagree","opp",1),("lower wall is nearer","lower",1),
    ("within 30 min of London AM clock","lam",1),("within 30 min of London PM clock","lpm",1),
    ("within 30 min of NY 08:30 clock","ny",1),("within 30 min of NY cash clock","cash",1)]


def obs(c):
    flat=c.x[:,1,0];incline=c.x[:,1,1]
    ok=np.isfinite(flat[:,0])&np.isfinite(incline[:,0])
    with np.errstate(divide="ignore",invalid="ignore"):
        values=dict(ratio=1/flat[:,23],cycle=flat[:,5],both=np.minimum(flat[:,3],flat[:,4]),
                   cross=flat[:,6],outside=flat[:,11],edge=abs(flat[:,2]-.5),compress=flat[:,15],expand=-flat[:,15],
                   asym=flat[:,16],atr=flat[:,17],eff=flat[:,18],slope=abs(incline[:,1]),
                   opp=(flat[:,2]<=.5)!=(incline[:,2]<=.5),lower=(flat[:,2]<=.5),
                   lam=abs(c.clocks[:,6])<=1/3,lpm=abs(c.clocks[:,7])<=1/3,
                   ny=abs(c.clocks[:,10])<=1/3,cash=abs(c.clocks[:,11])<=1/3)
    x=np.column_stack([values[n]>=bar for _,n,bar in PREDICATES])
    return x,ok


def specs():
    real=[dict(depth=depth,z=z,nfill=minimum,nday=days,force=force,seed=0) for depth,z,minimum,days,force in
          itertools.product([0,1,2],[0.,.75],[12,48],[6],[False,True])]
    nulls=[dict(depth=2,z=z,nfill=minimum,nday=6,force=False,seed=12000+k)
           for k in range(24) for z,minimum in [(0.,12),(.75,48)]]
    return real+nulls


def arm_node(index):
    return {"action":int(ARMS[index]) if index>=0 else -1}


def fit(c,train,cfg):
    x,ok=obs(c);idx=train[ok[train]]
    dnum,day=np.unique(c.dates[idx],return_inverse=True);nd=len(dnum)
    x=x[idx]
    y=c.y[idx[:,None],ARMS[None,:],:]
    if cfg["seed"]:
        donor=np.arange(len(idx));rng=np.random.default_rng(cfg["seed"])
        b=(c.stamps[idx]//(3600*10**9)%24)//4
        for g in pd.DataFrame(dict(day=day,b=b)).groupby(["day","b"]).indices.values():donor[g]=rng.permutation(g)
        y=y[donor]
    raw=y[...,1];fired=(y[...,0]==1)
    scale,tilt=cl.INDEX[ARMS,:2].T
    risk=np.maximum(.5,.25*c.x[idx[:,None],scale[None,:],tilt[None,:],0])
    # Only the fitting score charges censored attempts -1R; honest replay retains explicit unknown status.
    conservative=np.where(np.isfinite(raw),raw,-risk)
    def best_leaf(mask):
        ii=np.flatnonzero(mask)
        if not len(ii):return 0.,arm_node(-1)
        # Date order is stable on these rows; aggregate all candidate returns without mixing separate days.
        codes=day[ii];starts=np.r_[0,np.flatnonzero(codes[1:]!=codes[:-1])+1]
        cash=np.zeros((nd,len(ARMS)));fills=np.zeros_like(cash)
        cash[codes[starts]]=np.add.reduceat(conservative[ii],starts,axis=0)
        fills[codes[starts]]=np.add.reduceat(fired[ii],starts,axis=0)
        value=cash.sum(0)-cfg["z"]*cash.std(0,ddof=1)*np.sqrt(nd)
        allowed=(fills.sum(0)>=cfg["nfill"])&((fills>0).sum(0)>=cfg["nday"])
        if not allowed.any():return 0.,arm_node(-1)
        value[~allowed]=-np.inf;j=int(value.argmax())
        if not cfg["force"] and value[j]<=0:return 0.,arm_node(-1)
        return float(value[j]),arm_node(j)
    def splits(mask,skip):
        scored=[]
        for j in range(x.shape[1]):
            if j==skip:continue
            hi=mask&x[:,j];lo=mask&~x[:,j]
            high,nodeh=best_leaf(hi);low,nodel=best_leaf(lo)
            if nodeh==nodel:continue
            scored.append((high+low,j,{"predicate":j,"true":nodeh,"false":nodel}))
        return sorted(scored,key=lambda z:(-z[0],z[1]))
    all_=np.ones(len(day),bool);best,tree=best_leaf(all_)
    if not cfg["depth"]:return tree
    roots=splits(all_,-1)
    if roots and roots[0][0]>best:best,_,tree=roots[0]
    if cfg["depth"]==2:
        for _,j,original in roots[:5]:
            node=original.copy();score=0.
            for key,mask in [("true",x[:,j]),("false",~x[:,j])]:
                base,sub=best_leaf(mask);candidates=splits(mask,j)
                if candidates and candidates[0][0]>base:base,_,sub=candidates[0]
                score+=base;node[key]=sub
            if score>best:best,tree=score,node
    return tree


def predict(c,idx,tree):
    x,ok=obs(c);xx=x[idx];active=ok[idx];sel=np.full(len(idx),-1)
    def assign(mask,node):
        if "action" in node:sel[mask]=node["action"];return
        b=xx[:,node["predicate"]]
        assign(mask&b,node["true"]);assign(mask&~b,node["false"])
    assign(active,tree)
    return sel


def readable(node):
    if "action" in node:
        i=node["action"]
        if i<0:return "WAIT"
        s,k,t,side=cl.INDEX[i]
        return {"action":i,"history_s":[180,360,540][s],"shape":["flat","tilted"][k],
                "tactic":int(t),"entry_role":["nearest","other","OCO"][side]}
    return {"if":PREDICATES[node["predicate"]][0],"then":readable(node["true"]),"otherwise":readable(node["false"])}


def run(train,test,out,cutoff):
    out.mkdir(parents=True,exist_ok=True)
    corpus=cl.load(train,True)
    if max(corpus.dates)>="2026-03-01":raise ValueError("Invalid training bounds")
    cfg=dict(input=sha256(train/"complete.json"),source=sha256(Path(__file__)),contract=sha256(Path(__file__).with_name("rule_search_protocol.json")),
             predicates=PREDICATES,arms=ARMS.tolist(),search=specs(),cutoff=cutoff)
    file=out/"protocol.json"
    if file.exists() and json.loads(file.read_text())!=json.loads(json.dumps(cfg)):raise ValueError("Program search settings changed")
    write_json(file,cfg)
    for i,spec in enumerate(specs()):
        dest=out/f"trial_{i:03d}.parquet"
        if dest.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(cutoff):break
        timer=perf_counter();frames=[];trees=[]
        for lo,hi in cl.FOLDS:
            tree=fit(corpus,np.flatnonzero(corpus.dates<lo),spec)
            idx=np.flatnonzero((corpus.dates>=lo)&(corpus.dates<hi))
            frames.append(cl.summary(cl.ledger(corpus,idx,predict(corpus,idx,tree))))
            trees.append(dict(month=lo,tree=readable(tree)))
        tmp=dest.with_suffix(".partial");pd.concat(frames,ignore_index=True).to_parquet(tmp,index=False)
        write_json(dest.with_suffix(".json"),trees);tmp.replace(dest)
        if i%8==0:print(i,round(perf_counter()-timer,1),flush=True)
    ranked=[]
    for f in sorted(out.glob("trial_*.parquet")):
        i=int(f.stem[-3:]);a=pd.read_parquet(f);d=a.groupby("date").net.sum()/4
        ranked.append(dict(trial=i,**specs()[i],net=d.sum(),score=d.mean()-d.sem(),fills=int(a.fills.sum()),orders=int(a.attempt.sum())))
    rank=pd.DataFrame(ranked).sort_values(["score","depth","trial"],ascending=[False,True,True]);rank.to_csv(out/"ranking.csv",index=False)
    real=rank[rank.seed.eq(0)];rows={}
    for role,mask in [("primary",~real.force),("relaxed",~real.force&real.orders.gt(0)),("forced",real.force),
                      ("constant",real.force&real.depth.eq(0)),("one_split",real.depth.eq(1)&~real.force)]:
        subset=real[mask]
        if len(subset):
            rec=subset.iloc[0]
            tree=fit(corpus,np.arange(len(corpus.dates)),specs()[int(rec.trial)])
            if role=="primary" and rec.score<=0:tree={"action":-1}
            rows[role]=dict(trial=int(rec.trial),tree=tree,readable=readable(tree))
    rows["wait"]=dict(tree={"action":-1},readable="WAIT")
    write_json(out/"freeze.json",dict(roles=rows,rank=sha256(out/"ranking.csv")))
    causal=cl.load(test,False);idx=np.arange(len(causal.dates))
    decisions=pd.DataFrame(dict(date=causal.dates,stamp=causal.stamps))
    for role,z in rows.items():decisions[role]=predict(causal,idx,z["tree"])
    decisions.to_parquet(out/"decisions.parquet",index=False)
    write_json(out/"seal.json",dict(freeze=sha256(out/"freeze.json"),hash=sha256(out/"decisions.parquet"),fields=["time","x"]))
    full=cl.load(test,True);info=[]
    for role in rows:
        raw=cl.ledger(full,idx,decisions[role].to_numpy());info.append(cl.summary(raw).assign(role=role))
    daily=pd.concat(info);daily.to_csv(out/"evaluation_days.csv",index=False)
    from .corridor_evaluate import summarize_daily
    summarize_daily(daily).to_csv(out/"summary.csv",index=False)
    write_json(out/"receipt.json",dict(trials=len(ranked),decisions=sha256(out/"decisions.parquet"),summary=sha256(out/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["train","test","out"]:p.add_argument(name,type=Path)
    p.add_argument("--cutoff",default="2026-11-18T10:12:00Z");a=p.parse_args();run(a.train,a.test,a.out,a.cutoff)
