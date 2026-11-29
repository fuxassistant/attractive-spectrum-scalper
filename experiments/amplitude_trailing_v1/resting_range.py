"""Standing one-lot entry at a pre-announced range wall and queue-certified take profit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum.market import queue
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from . import passive_study as ps
from . import resting_range_legacy as legacy
from .rotation_data import _even_round,bracket
from .build import snap,write_json

NS=10**9
LAT=100_000_000


def fifo(tape,req):
    if not req:return {}
    v=np.asarray(req,dtype=np.int64)
    status,clock,proof,ahead=queue.probe(tape,v[:,1],v[:,2],v[:,3],v[:,4])
    queue.check_fill_proofs(tape,v[:,1],v[:,2],v[:,3],status,clock)
    return {int(k):(int(s),int(t),int(p),int(a)) for k,s,t,p,a in zip(v[:,0],status,clock,proof,ahead)}


def arrange(day,ends,action,fill):
    side=action["side"];stop=action["stop_level"];tp=action["target_level"]
    i=np.searchsorted(day.t_ns,fill,side="right")-1
    end=ends[np.searchsorted(ends,i,side="right")];support=day.t_ns[end-1]
    deadline=fill+540*NS
    st=day.t_ns[i:end]
    right=np.searchsorted(st,deadline,side="right")
    st=st[:right]
    mark=day.bid[i:i+right] if side==1 else day.ask[i:i+right]
    final=np.r_[np.flatnonzero(st[1:]!=st[:-1]),len(st)-1]
    hits=np.flatnonzero(side*(mark[final]-stop)<=1e-9)
    breach=max(fill,st[final[hits[0]]]) if len(hits) else deadline
    submit=fill+LAT
    if breach==fill:
        return dict(send=False,exit_ns=submit,px=np.nan,proof="stop_at_fill",support=support)
    cancel=min(breach+LAT,deadline-LAT)
    if submit>support:return dict(send=False,exit_ns=-1,px=np.nan,proof="unknown",support=support)
    q=np.searchsorted(day.t_ns,submit,side="right")-1
    px=day.bid[q] if side==1 else day.ask[q]
    if side*(px-tp)>=-1e-9:
        return dict(send=False,exit_ns=submit,px=px,proof="marketable_tp",support=support)
    return dict(send=True,place=submit+1,cancel=int(cancel),exit_ns=min(cancel+LAT,deadline),
                px=np.nan,proof="cancel_then_market" if breach<deadline else "scheduled_market",support=support)


def mark_outcome(day,side,fill,paid,exit_ns,exit_px,include_terminal_quote=True):
    i=np.searchsorted(day.t_ns,fill,side="right")-1
    # A certified passive fill is already cash when that publication's final
    # BBO becomes observable. An aggressive close instead pays the terminal BBO.
    j=np.searchsorted(day.t_ns,exit_ns,side="right" if include_terminal_quote else "left")-1
    t=day.t_ns[i:j+1];quote=day.bid[i:j+1] if side==1 else day.ask[i:j+1]
    final=np.r_[np.flatnonzero(t[1:]!=t[:-1]),len(t)-1] if len(t) else np.array([],dtype=int)
    marks=np.r_[0.,side*(quote[final]-paid),side*(exit_px-paid)]
    return side*(exit_px-paid)-.30,max(0.,-marks.min()),float((np.maximum.accumulate(marks)-marks).max())


def exact_geometry(lower,upper,mid,side,inset):
    """All observed edges are native integer half ticks, all order prices whole ticks."""
    low2=int(np.rint(lower*20));high2=int(np.rint(upper*20));mid2=int(np.rint(mid*20))
    width2=high2-low2
    if width2<=0:raise ValueError("Invalid exact corridor width")
    edge2=low2 if side==1 else high2
    fraction100=int(round(inset*100))
    entry=_even_round(100*edge2+side*width2*fraction100,200)/10.
    _,target,stop=bracket(side,low2/20.,width2/20.,.50,.10)
    nearest=1 if 2*(mid2-low2)<=width2 else -1
    return dict(width=width2/20.,position=(mid2-low2)/width2,near=(side==nearest),
                target_level=target,stop_level=stop,risk_unit=max(.5,.25*width2/20.),
                entry_limit=entry,at_or_beyond_origin=(side*(mid2-2*round(entry*10))<=0))


def collect(study,out,record,tape,exact=False):
    if not exact:return legacy.collect(study,out,record,tape)
    date=record["entry"]["selection"]["date"];day=episodes.load_native(date)
    ends=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)]
    last=np.flatnonzero((tape["flags"]&128)!=0)
    if not len(last) or last[-1]!=len(tape["ts"])-1 or not np.array_equal(day.t_ns,tape["ts"][last]):
        raise ValueError("BBO/F_LAST times differ")
    tape=tape.copy();tape["ts"]=np.repeat(day.t_ns,np.diff(np.r_[-1,last]))
    source=study/"days"/date
    orig=pd.read_parquet(source/"origins.parquet")
    defs=pd.read_parquet(source/"entries.parquet",columns=["origin_id","side"]).drop_duplicates()
    pre=orig[orig.eligible].merge(defs,on="origin_id",validate="one_to_many")
    actions=[];requests=[]
    for o in pre.itertuples():
        start=o.decision_ns+LAT
        q=np.searchsorted(day.t_ns,start,side="right")-1
        i=o.quote_index;end=ends[np.searchsorted(ends,i,side="right")]
        support=day.t_ns[end-1]
        for inset in [0.,.15]:
            geometry=exact_geometry(o.lower,o.upper,o.mid,o.side,inset)
            limit=geometry["entry_limit"]
            reject=(limit>=day.ask[q]-1e-8 if o.side==1 else limit<=day.bid[q]+1e-8) if start<=support else False
            for ttl in [15,60,120]:
                key=len(actions);expiry=o.decision_ns+ttl*NS
                action=dict(date=date,origin_id=o.origin_id,side=o.side,inset=inset,ttl=ttl,
                    spread=o.spread,cycles=o.iterations,efficiency=o.path_efficiency,
                    outside=o.outside_fraction,center_shift=o.center_shift_frac,width_change=o.width_change_frac,
                    segment=o.segment,entry_arrival=start,entry_expiry=expiry,support=support,reject=reject,**geometry)
                actions.append(action)
                if not reject and start<=support:requests.append([key,start+1,o.side,round(limit*NS),expiry])
    certified=fifo(tape,requests);exit_orders=[];after={}
    for k,a in enumerate(actions):
        s,fill,proof,ahead=certified.get(k,(queue.EXPIRED,0,0,0))
        a["ahead"]=ahead if k in certified else np.nan
        a["entry_proof"]=queue.KIND[proof] if s==queue.FILLED and fill<=a["support"] else (
             "post_reject" if a["reject"] else "unknown" if s in (queue.CENSORED,queue.UNPLACED) or a["support"]<a["entry_expiry"] else "expired")
        filled=a["entry_proof"] in ["behind","worse","through","refill"]
        status=1 if filled else 2 if a["entry_proof"]=="unknown" else 0
        a.update(entry_status=status,fill_ns=fill if filled else -1,exit_proof="",exit_px=np.nan,exit_ns=-1)
        for m in ["active_net","active_mae","active_dd","rest_net","rest_mae","rest_dd"]:
            a[m]=0. if status==0 and m.endswith("net") else np.nan
        if not filled:continue
        from types import SimpleNamespace
        result=ps.path_exit(day,ends,fill,a["entry_limit"],SimpleNamespace(**a))[0]
        if result[0]==1:a["active_net"],a["active_mae"],a["active_dd"]=result[1:4]
        meta=arrange(day,ends,a,fill);after[k]=meta
        if meta["send"]:exit_orders.append([k,meta["place"],-a["side"],round(a["target_level"]*NS),meta["cancel"]])
    exits=fifo(tape,exit_orders)
    for k,m in after.items():
        a=actions[k];s,stamp,proof,_=exits.get(k,(queue.EXPIRED,0,0,0))
        if s==queue.FILLED and stamp<=m["support"]:
            when,price,reason=stamp,a["target_level"],"queue_"+queue.KIND[proof]
        elif s in (queue.CENSORED,queue.UNPLACED) or m["exit_ns"]<0 or m["exit_ns"]>m["support"]:
            a["exit_proof"]="unknown";continue
        else:
            when,reason=m["exit_ns"],m["proof"]
            j=np.searchsorted(day.t_ns,when,side="right")-1
            price=m["px"] if np.isfinite(m["px"]) else day.bid[j] if a["side"]==1 else day.ask[j]
        a["rest_net"],a["rest_mae"],a["rest_dd"]=mark_outcome(day,a["side"],a["fill_ns"],a["entry_limit"],when,price,
                                                               include_terminal_quote=not reason.startswith("queue_"))
        a["exit_proof"],a["exit_px"],a["exit_ns"]=reason,price,when
    dest=out/(date+".parquet");tmp=dest.with_suffix(".partial")
    pd.DataFrame(actions).to_parquet(tmp,index=False,compression="zstd");tmp.replace(dest)


def member(args):
    if len(args)==4 or not args[4]:return legacy.member(args[:4])
    m,rows,study,out,_=args
    by={r["key"]:r for r in rows};jobs=[dict(key=r["key"],**{n:r["entry"][n] for n in ["first_ordinal","last_ordinal","route","records"]})
        for r in rows if not (out/(r["entry"]["selection"]["date"]+".parquet")).exists()]
    if jobs:
        for key,tape in queue.capture_tapes(m["archive"],m["member"],jobs,262144):collect(study,out,by[key],tape,True)
    print(m["key"],flush=True)


def build(study,out,jobs,period,exact=False):
    if not exact:return legacy.build(study,out,jobs,period)
    cat=episodes._development_catalog();dates=[d for d in sorted(cat) if (d<"2026-03-01")== (period=="train")]
    members={m["key"]:m for m in json.loads((episodes.CATALOG/"run_config.json").read_text())["members"]}
    grouped={}
    for d in dates:
        rec=cat[d];grouped.setdefault(rec["entry"]["member_key"],[]).append(rec)
    ds=out/"days";ds.mkdir(parents=True,exist_ok=True)
    cfg=dict(dates=dates,source=sha256(Path(__file__)),parent=sha256(study/"receipt.json"),
             queue_kernel=sha256(Path(queue.__file__)),protocol=sha256(Path(__file__).with_name("resting_range_exact_protocol.json")),
             historical=sha256(Path(legacy.__file__)),arithmetic=sha256(Path(__file__).with_name("rotation_data.py")),
             active_exit_source=sha256(Path(ps.__file__)),active_kernel=sha256(Path(ps.dyn.__file__)),exact=True)
    pp=out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=cfg:raise ValueError("Resting protocol changed")
    write_json(pp,cfg)
    with ProcessPoolExecutor(max_workers=jobs) as pool:list(pool.map(member,[(members[k],v,study,ds,True) for k,v in grouped.items()]))
    write_json(out/"complete.json",{d:sha256(ds/(d+".parquet")) for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--period",choices=["train","test"],default="train");p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--exact",action="store_true",help="Use exact half-tick geometry, rational nearest-even prices and passive terminal cash mark")
    a=p.parse_args();build(a.study,a.out,a.jobs,a.period,a.exact)
