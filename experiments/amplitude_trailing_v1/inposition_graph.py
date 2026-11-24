"""Counterfactual finite-horizon stop-control graph on native executable signed marks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

NS=1_000_000_000
CADENCE=5*NS
END=540*NS
HOLD,BE,TIGHT,WIDE,CLOSE=range(5)
OBS=["net_r","age_s","incumbent_r","peak_r","adverse_r","drawdown_r","now_giveback_r","target_left_r",
     "recent_2s","recent_5s","recent_15s","oscillation_15s","width","spread","iterations","center_shift",
     "width_change","side","local_fraction","time_sin","time_cos","risk"]
TERMINAL=["net","mae","giveback","hold_s","final_stop_ticks"]


@njit(cache=True)
def proposals(mark,stop,peak,risk,fee):
    proposed=np.array([stop, np.ceil(fee-1e-9), np.ceil(peak-.40*risk-1e-9),
                       np.ceil(peak-.90*risk-1e-9),stop])
    active=np.ones(5,np.bool_)
    for i in range(1,4):
        active[i]=stop<proposed[i]<=mark-1
        # A wider stop rounding to the same tick is an identical action.
        if i>1:
            for j in range(1,i):
                if active[j] and proposed[i]==proposed[j]:active[i]=False
    return proposed,active


@njit(cache=True)
def advance(t,marks,support,state,action,risk,target,fee=3.,latency=100000000):
    clock,cur,stop,peak,trough,drawdown=state
    now=int(clock);cur=int(cur)
    limit=min(END,now+CADENCE)
    proposed,allowed=proposals(marks[cur],stop,peak,risk,fee)
    if not allowed[action]:
        return -3,state,np.full(5,np.nan)
    submit=now+latency if action not in (0,4) else END+1
    exit_at=min(now+latency,END) if action==4 else END
    pending=action==4
    while True:
        price=marks[cur]
        peak=max(peak,price);trough=min(trough,price);drawdown=max(drawdown,peak-price)
        if now==exit_at:
            terminal=np.array([(price-fee)/10.,-trough/10.,drawdown/10.,now/NS,stop])
            return -1,np.array([float(now),cur,stop,peak,trough,drawdown]),terminal
        if not pending:
            if price<=stop or price>=target:
                pending=True;submit=END+1;exit_at=min(now+latency,END)
            elif now==submit:
                if proposed[action]<=price-1 and proposed[action]>stop:stop=proposed[action]
                submit=END+1
        if now==limit and not pending:
            return 0,np.array([float(now),cur,stop,peak,trough,drawdown]),np.full(5,np.nan)
        nxt=min(exit_at,submit)
        if not pending:nxt=min(nxt,limit)
        if cur+1<len(t):nxt=min(nxt,t[cur+1])
        if nxt>support:return -2,state,np.full(5,np.nan)
        if cur+1<len(t) and t[cur+1]==nxt:cur+=1
        now=nxt


@njit(cache=True)
def observed(t,marks,state,risk,tp,fee):
    tick,cur,stop,peak,trough,dd=state
    tick=int(tick);cur=int(cur);px=marks[cur]
    out=np.empty(12)
    out[:8]=np.array([(px-fee)/risk,tick/NS,stop/risk,peak/risk,-trough/risk,dd/risk,(peak-px)/risk,(tp-px)/risk])
    for j,sec in enumerate((2,5,15)):
        prev=max(0,np.searchsorted(t,max(0,tick-sec*NS),side="right")-1)
        out[8+j]=(px-marks[prev])/risk
        if sec==15:
            travel=0.
            for k in range(prev+1,cur+1):travel+=abs(marks[k]-marks[k-1])
            out[11]=travel/risk
    return out


def build_graph(t,marks,support,risk,stop,target,extra):
    # Distinct histories reaching the same time and incumbent stop have identical future dynamics.
    initial=np.array([0.,0.,float(stop),max(0.,marks[0]),min(0.,marks[0]),max(0.,-marks[0])])
    code,first,end=advance(t,marks,support,initial,HOLD,risk,target)
    if code<0:return int(code),end,[],[],[],[]
    states=[first];where={(int(first[0]),int(first[2])):0}
    obs=[];links=[];ends=[];masks=[]
    for current in states:
        out=np.full((5,5),np.nan,dtype="float32")
        nexts=np.full(5,-3,dtype=np.int32)
        obs.append(np.r_[observed(t,marks,current,risk,target,3.),extra])
        _,allowed=proposals(marks[int(current[1])],current[2],current[3],risk,3.)
        masks.append(allowed)
        for a in np.flatnonzero(allowed):
            code,nxt,term=advance(t,marks,support,current,int(a),risk,target)
            if code<0:
                nexts[a]=code;out[a]=term
            else:
                key=int(nxt[0]),int(nxt[2])
                if key not in where:
                    where[key]=len(states);states.append(nxt)
                nexts[a]=where[key]
        ends.append(out);links.append(nexts)
    return 0,np.full(5,np.nan),obs,links,ends,masks


def one(args):
    paths,out,date=args
    dest=out/(date+".npz")
    if dest.exists():return
    frame=pd.read_parquet(paths/(date+".parquet"))
    frame=frame[frame.entry_mode.eq("return")].copy()
    with np.load(paths/(date+".npz")) as p:t,mark,ref,sup=(p[k] for k in ["t","mark","refs","support"])
    roots=[];cash=[];x=[];edges=[];end=[];masks=[];owners=[]
    for i,row in enumerate(frame.itertuples()):
        value=np.full(5,np.nan);root=-2
        if row.entry_status in (0,3):
            root=-1;value[:3]=0.
        elif row.entry_status==1:
            ix=row.Index;sl=slice(ref[ix],ref[ix+1])
            stop=round((row.stop_level-row.entry_price)*row.side*10)
            tp=round((row.target_level-row.entry_price)*row.side*10)
            sec=(row.decision_ns//NS)%86400/86400*2*np.pi
            extra=[row.width,row.spread,row.iterations,row.center_shift_frac,row.width_change_frac,row.side,
                   row.position_frac,np.sin(sec),np.cos(sec),row.risk_unit]
            root,value,obs,nxt,terminal,mask=build_graph(t[sl],mark[sl],sup[ix],row.risk_unit*10,stop,tp,extra)
            if obs:
                root=len(x)
                adjacency=np.asarray(nxt,dtype=np.int32)
                adjacency[adjacency>=0]+=root
                edges.extend(adjacency);end.extend(terminal);masks.extend(mask);x.extend(obs);owners.extend([i]*len(obs))
        roots.append(root);cash.append(value)
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,entry_id=frame.entry_id.to_numpy(),origin_id=frame.origin_id.to_numpy(),
                 entry_status=frame.entry_status.to_numpy(),risk=frame.risk_unit.to_numpy(),roots=np.array(roots,int),
                 cash=np.array(cash,np.float32),x=np.asarray(x,np.float32).reshape(-1,len(OBS)),
                 next=np.asarray(edges,np.int32).reshape(-1,5),end=np.asarray(end,np.float32).reshape(-1,5,5),
                 mask=np.asarray(masks,bool).reshape(-1,5),owner=np.asarray(owners,np.int32))
    dest.with_suffix(".partial").replace(dest)


def build(paths,out,jobs,period):
    dates=sorted(json.loads((paths/"complete.json").read_text()))
    dates=[d for d in dates if (d<"2026-03-01")== (period=="train")]
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(source=sha256(Path(__file__)),input=sha256(paths/"complete.json"),contract=sha256(Path(__file__).with_name("inposition_protocol.json")),
             dates=dates,obs=OBS,terminal=TERMINAL,period=period,gate_s=5,latency_ms=100)
    spec=out/"protocol.json"
    if spec.exists() and json.loads(spec.read_text())!=cfg:raise ValueError("Different graph contract")
    write_json(spec,cfg)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,_ in enumerate(pool.map(one,[(paths,out,d) for d in dates])):
            if (i+1)%10==0:print("completed",i+1,"/",len(dates),flush=True)
    write_json(out/"complete.json",{d:sha256(out/(d+".npz")) for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--period",choices=["train","test"],default="train");p.add_argument("--jobs",type=int,default=1)
    a=p.parse_args();build(a.paths,a.out,a.jobs,a.period)
