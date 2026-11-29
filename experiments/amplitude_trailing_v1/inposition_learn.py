"""Fitted Q-iteration with raw and potential-shaped rewards on the same finite native-quote graph."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from .build import write_json
from .profit_search import FOLDS
from . import inposition_graph as game
from experiments.amplitude_oracle_v1.run import sha256

ITERATIONS=[1,3,6,12]
MARGINS=[0.,.05,.15]
SEED=336


@dataclass
class Graph:
    x: np.ndarray
    allowed: np.ndarray
    edges: np.ndarray
    outcomes: np.ndarray
    positions: pd.DataFrame
    owner: np.ndarray
    starts: np.ndarray
    passive: np.ndarray


def load(root,lo="",hi="9999",decisions_only=False):
    xs=[];masks=[];edges=[];ends=[];owners=[];positions=[];starts=[];passive=[]
    dates=sorted(json.loads((root/"complete.json").read_text()))
    nd=nt=0
    for d in dates:
        if not lo<=d<hi:continue
        with np.load(root/(d+".npz")) as p:
            x,mask=p["x"],p["mask"]
            xs.append(x);masks.append(mask)
            if not decisions_only:
                e=p["next"];e[e>=0]+=nd;edges.append(e);ends.append(p["end"])
                r=p["roots"];r[r>=0]+=nd;starts.append(r);passive.append(p["cash"])
            owner=p["owner"]
            owners.append(owner+nt)
            f=pd.DataFrame(dict(date=d,entry_id=p["entry_id"],origin=p["origin_id"],risk=p["risk"],status=p["entry_status"]))
            positions.append(f);nd+=len(x);nt+=len(f)
    cat=lambda items: np.concatenate(items) if items else None
    return Graph(cat(xs),cat(masks),cat(edges),cat(ends),pd.concat(positions,ignore_index=True),cat(owners),cat(starts),cat(passive))


def phi(g):
    return np.clip(g.x[:,0].astype(float),-4.,4.)


def features(g,idx,actions):
    b=np.eye(5,dtype=np.float32)[actions]
    return np.column_stack([np.nan_to_num(g.x[idx],nan=-1000),b])


def calc_q(m,g):
    i,a=np.nonzero(g.allowed)
    q=np.full(g.allowed.shape,-np.inf)
    q[i,a]=np.round(m.predict(features(g,i,a)),7)
    return q


def choice(q,margin):
    ch=q.argmax(axis=1)
    ch[q.max(1)<=q[:,game.HOLD]+margin]=game.HOLD
    return ch


def strategy_menu():
    out=[]
    for trees,depth,leaf in [(32,6,30),(72,8,20),(100,11,10),(120,7,45)]:
        for budget in [.25,1.,.5]:
            for mode in ["raw","shaped","raw_phi_init","shaped_matched"]:
                out.append(dict(trial=len(out),trees=trees,depth=depth,leaf=leaf,budget=budget,mode=mode))
    return out


def fits(g,spec,limit=12):
    pos=g.positions
    # The same nested set of complete origin groups is used for every reward representation.
    rng=np.random.default_rng(SEED)
    chosen=rng.random(len(pos))<spec["budget"]
    i,a=np.nonzero((g.edges>=-1)&g.allowed&chosen[g.owner,None])
    link=g.edges[i,a];dollar=g.outcomes[i,a,0]
    risk=pos.risk.to_numpy()[g.owner[i]]
    potential=phi(g)
    shaped=spec["mode"].startswith("shaped")
    shape=potential if shaped else np.zeros(len(potential))
    v=potential if spec["mode"]=="raw_phi_init" else -potential if spec["mode"]=="shaped_matched" else np.zeros(len(potential))
    terminal=link==-1
    zero_reward=np.where(terminal,dollar/risk,0.)
    adjustment=np.where(terminal,0.,shape[link.clip(min=0)])-shape[i]
    sample=features(g,i,a)
    # Rows from the same position share one vote within their day, independent of how many stop levels are reachable.
    counts=np.bincount(g.owner[i],minlength=len(pos))
    active=counts>0
    daily=pos[active].groupby("date").size()
    sample_weight=1./counts[g.owner[i]]/pos.date.map(daily).to_numpy()[g.owner[i]]
    sample_weight/=sample_weight.mean()
    for it in range(1,limit+1):
        y=zero_reward+adjustment+np.where(terminal,0.,v[link.clip(min=0)])
        m=ExtraTreesRegressor(n_estimators=spec["trees"],max_depth=spec["depth"],min_samples_leaf=spec["leaf"],
                random_state=SEED+it,max_features=.85,n_jobs=2)
        m.fit(sample,y,sample_weight=sample_weight);m.n_jobs=1
        v=calc_q(m,g).max(axis=1)
        if it in ITERATIONS:yield it,m


def replay(g,ch):
    result=g.passive.copy();visits=np.zeros(len(g.starts),int);actions=np.zeros((len(g.starts),5),int)
    for i,start in enumerate(g.starts):
        node=start
        while node>=0:
            a=ch[node];visits[i]+=1;actions[i,a]+=1
            if not g.allowed[node,a] or visits[i]>108:raise ValueError("Infeasible policy history")
            child=g.edges[node,a]
            if child<0:
                result[i]=g.outcomes[node,a]
                break
            node=child
    frame=g.positions.copy()
    frame[game.TERMINAL]=result
    frame["visits"]=visits
    frame["close_order"]=actions[:,4]>0
    frame["amend_order"]=actions[:,1:4].sum(1)>0
    r=frame.risk
    frame["strict"]=frame.net.ge(.5*r-1e-6)&frame.mae.le(.75*r+1e-6)&frame.giveback.le(r+1e-6)
    frame["favorable"]=frame.net.gt(1e-6)&frame.mae.le(1.5*r+1e-6)&frame.giveback.le(2*r+1e-6)
    return frame


def days(f,base):
    delta=f.net-base.net
    return f.assign(delta=delta,unknown=f.net.isna(),paired=delta.notna(),changed=delta.abs().gt(1e-6),
           mae_saved=base.mae-f.mae,dd_saved=base.giveback-f.giveback).groupby("date",as_index=False).agg(
           proposals=("entry_id","size"),filled=("status",lambda x:(x==1).sum()),known=("net","count"),unknown=("unknown","sum"),
           net=("net","sum"),paired=("paired","sum"),delta=("delta","sum"),changed=("changed","sum"),
           strict=("strict","sum"),favorable=("favorable","sum"),close_order=("close_order","sum"),
           amend_order=("amend_order","sum"),mae_saved=("mae_saved","sum"),dd_saved=("dd_saved","sum"))


def oracle(g):
    n=len(g.x);p=phi(g);raw=np.full(n,-np.inf);shp=raw.copy();err=0.;action_mismatch=0
    risk=g.positions.risk.to_numpy()[g.owner]
    for i in range(n-1,-1,-1):
        e=g.edges[i];ok=np.flatnonzero((e>=-1)&g.allowed[i])
        if not len(ok):continue
        terminal=e[ok]==-1;ch=e[ok].clip(min=0)
        v=np.where(terminal,g.outcomes[i,ok,0]/risk[i],raw[ch])
        w=np.where(terminal,g.outcomes[i,ok,0]/risk[i],shp[ch]+p[ch])-p[i]
        raw[i],shp[i]=v.max(),w.max()
        if np.isfinite(raw[i]):
            err=max(err,abs(raw[i]-p[i]-shp[i]))
            action_mismatch+=int(np.round(v,7).argmax()!=np.round(w+p[i],7).argmax())
    return dict(nodes=n,known_optima=int(np.isfinite(raw).sum()),max_error=err,changed_argmax=action_mismatch)


def search(data,out,cutoff):
    out.mkdir(parents=True,exist_ok=True)
    config=dict(input=sha256(data/"complete.json"),source=sha256(Path(__file__)),folds=FOLDS,trials=strategy_menu(),
                cutoff=cutoff,margins=MARGINS,iterations=ITERATIONS,
                freeze="select raw economic delta per day minus one standard error, exact tie lower complexity and larger threshold. Compare vs immediate close separately.")
    protocol=out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=json.loads(json.dumps(config)):
        raise ValueError("FQI design changed")
    write_json(protocol,config)
    folds=[]
    for start,end in FOLDS:
        tr=load(data,hi=start);val=load(data,lo=start,hi=end)
        base=replay(val,np.zeros(len(val.x),int))
        folds.append((tr,val,base))
    test=oracle(folds[-1][0])
    write_json(out/"potential_invariance.json",test)
    if test["max_error"]>1e-6 or test["changed_argmax"]:raise ValueError("Shaping altered exact finite-horizon solution")
    for spec in strategy_menu():
        dest=out/("trial_%03d.parquet"%spec["trial"])
        if dest.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(cutoff):break
        begin=perf_counter();frames=[]
        for tr,val,base in folds:
            for it,m in fits(tr,spec):
                q=calc_q(m,val)
                for margin in MARGINS:
                    frames.append(days(replay(val,choice(q,margin)),base).assign(iteration=it,margin=margin))
        temp=dest.with_suffix(".partial")
        pd.concat(frames,ignore_index=True).to_parquet(temp,index=False);temp.replace(dest)
        print(spec["trial"],spec["mode"],spec["budget"],round(perf_counter()-begin,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--cutoff",default="2026-11-18T10:30:00Z")
    a=p.parse_args();search(a.data,a.out,a.cutoff)
