"""Package every sealed spot quote opportunity for an offline, prefix-first review."""
import argparse
import base64
import gzip
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from numba import njit

from . import spot_depth_game as g
from . import kernel
from .build import sha256, write_json
from .spot_depth_tape import DATES, NS


@njit(cache=True)
def accepted_trail(t,bid,ask,enter,exit_,side,tp,sl,risk,act,dist,fee):
    i=np.searchsorted(t,enter,side="right")-1
    entry=ask[i] if side==1 else bid[i];initial=side*sl;stop=initial
    pending=-1;proposal=np.nan;closing=False;clock=enter
    changes=[(-1,0.)]
    while clock<exit_:
        mark=side*(bid[i] if side==1 else ask[i]); gross=mark-side*entry
        if not closing:
            if mark>=side*tp or mark<=stop+(1e-9 if len(changes)>1 else 0.):
                closing=True;pending=-1
            else:
                if pending==clock:
                    if mark-proposal>=.01-1e-9:
                        stop=proposal;changes.append((clock-enter,side*stop))
                    pending=-1
                if pending<0 and (len(changes)>1 or gross-fee+1e-9>=act*risk):
                    px=kernel._proposal(mark,side*entry,stop,dist*risk,np.nan,.01,fee)
                    if np.isfinite(px):pending=clock+g.LATENCY;proposal=px
        nxt=exit_
        if i+1<len(t):nxt=min(nxt,t[i+1])
        if pending>clock:nxt=min(nxt,pending)
        if nxt<=clock:raise ValueError("Invalid native clock in trail display")
        i=np.searchsorted(t,nxt,side="right")-1;clock=nxt
    return changes[1:]


def rounded(v,n=3):
    return round(float(v),n) if np.isfinite(v) else None


def run(quote,xroot,yroot,policy,out):
    out.mkdir(parents=True,exist_ok=False)
    roles=pd.read_parquet(policy/"actions.parquet")
    cases=amended=accepted=0;data=[];example=None
    for day_id,date in enumerate(DATES):
        t,b,a,bs,az,seg=g.quote_tape(quote,date);day=pd.Timestamp(date,tz="UTC").value
        with np.load(xroot/(date+".npz")) as fp:x,edges,stamps,book=(fp[n] for n in ["x","edges","stamps","book"])
        with np.load(yroot/(date+".npz")) as fp:y=fp["y"]
        left=-12*60;last=20*3600+28*60
        sample=np.arange(left,last+1,dtype=np.int64);idx=np.searchsorted(t,day+sample*NS,side="right")-1
        valid=(idx>=0)&(seg[idx.clip(0)]>=0)&(day+sample*NS-t[idx.clip(0)]<=5*NS)
        prices=np.column_stack([np.rint(b[idx.clip(0)]*100),np.rint(a[idx.clip(0)]*100)]).astype(np.int32)
        prices[~valid]=0
        # Gaps inside a second can separate two otherwise visible endpoints. Encode segment keys for pen lifts.
        packet_seg=np.where(valid,seg[idx.clip(0)],-1)
        # Origin proposals use exact recorded events. The drawn second series is only a display.
        items=[];p=roles.loc[roles.date.eq(date)].reset_index(drop=True)
        if not np.array_equal(p.stamp,stamps):raise ValueError("Policy atlas clock mismatch")
        for i,now in enumerate(stamps):
            zones=[];records=[];plans=[]
            original=np.searchsorted(t,now,side="right")-1
            for s in (0,1):
                for ang in (0,1):
                    v=x[i,s,ang]
                    zones.append(None if not np.isfinite(v[0]) else [rounded(z,5) for z in [*edges[i,s,ang],*v[[1,2,3,4,5,6,11,15,17,18]]]])
            for j,(sc,ang,role,mode,exit_id) in enumerate(g.ARMS):
                row=y[i,j];status=int(row[0])
                lo,hi=edges[i,sc,ang]
                if np.isfinite(lo):
                    chosen=1 if (a[original]+b[original])*.5<=(hi+lo)*.5 else -1
                    if role:chosen=-chosen
                    spec=g.bracket(lo,hi,chosen,mode,exit_id)
                    plans.append([chosen,*[rounded(v,2) for v in spec[1:5]]])
                else:plans.append(None)
                if status!=1:
                    records.append([status]);continue
                side=int(row[8]);enter=int(now+round(row[4]));end=int(now+round(row[5]))
                pi,pj=np.searchsorted(t,[enter,end],side="right")-1
                fill=a[pi] if side==1 else b[pi];sold=b[pj] if side==1 else a[pj]
                moves=[]
                if exit_id>0:
                    lo,hi=edges[i,sc,ang];param=g.bracket(lo,hi,side,mode,exit_id);act,dist,_,_=g.EXITS[exit_id]
                    trace=accepted_trail(t,b,a,enter,end,side,param[3],param[4],max(.20,.25*(hi-lo)),act,dist,.20)
                    if len(trace)!=int(row[7]):raise AssertionError("Trace differs from scored native amendment count")
                    if trace and any(side*(r[1]-l[1])<=0 for l,r in zip(trace,trace[1:])):
                        raise AssertionError("Stop loosened on a published path")
                    moves=[[rounded((enter-now+offset)/NS,3),rounded(px,2)] for offset,px in trace]
                    if moves:
                        amended+=1;accepted+=len(moves)
                        if example is None and j==g.ARMS.index((0,0,0,1,1)):example=[day_id,i,j]
                risk=max(.20,.25*x[i,sc,ang,0])
                strict=row[1]>=.5*risk-1e-7 and row[2]<=.75*risk+1e-7 and row[3]<=risk+1e-7
                fav=row[1]>1e-7 and row[2]<=1.5*risk+1e-7 and row[3]<=2*risk+1e-7
                records.append([1,rounded(row[1]),rounded(row[2]),rounded(row[3]),rounded(row[4]/NS,3),rounded(row[5]/NS,3),
                                side,rounded(fill,2),rounded(sold,2),int(strict),int(fav),moves])
            items.append(dict(sec=int((now-day)//NS),z=zones,b=[rounded(z,4) for z in book[i]],
                              forced=int(p.forced.iloc[i]),primary=int(p.primary.iloc[i]),out=records,plans=plans))
            cases+=1
        data.append(dict(date=date,left=left,p=prices.tolist(),segment=packet_seg.astype(int).tolist(),cases=items))
    payload=orjson.dumps(dict(days=data,arms=g.ARMS,exits=g.EXITS,scales=g.SCALES,example=example))
    encoded=base64.b64encode(gzip.compress(payload,compresslevel=6,mtime=0)).decode("ascii")
    template=Path(__file__).with_suffix(".html")
    dest=out/"atlas.html";dest.write_text(template.read_text(encoding="utf8").replace("__COMPRESSED_DATA__",encoded),encoding="utf8")
    write_json(out/"receipt.json",dict(cases=cases,menu=len(g.ARMS),contracts=cases*len(g.ARMS),amended_contracts=amended,confirmed_moves=accepted,
            compressed_bytes=len(encoded),source=sha256(Path(__file__)),template=sha256(template),file=sha256(dest),
            protocol=sha256(policy/"seal.json"),labels=sha256(yroot/"complete.json"),quote=sha256(quote/"complete.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["quote","features","outcomes","policy","out"]:p.add_argument(n,type=Path)
    a=p.parse_args();run(a.quote,a.features,a.outcomes,a.policy,a.out)
