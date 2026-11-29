"""Prefix-only spot depth decisions and separately materialized counterfactual displayed-quote replays."""
import argparse
import itertools
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_EVEN

import numpy as np
import pandas as pd
from numba import njit

from experiments.amplitude_oracle_v1 import kernel as base
from . import corridor_state, kernel
from .build import sha256, write_json
from .spot_depth_tape import PRICE_SCALE,NS

SCALES=(360,720)
# (activation net R, distance R, target W, external stop W). HARD and FAST share entry, target and stop.
EXITS=((0.,0.,.5,.10),(.50,.35,.5,.10),(.75,.75,.85,.15))
ARMS=list(itertools.product(range(len(SCALES)),[0,1],[0,1],[0,1],range(len(EXITS))))
FIELDS=["status","net","mae","giveback","entry","exit","holding","updates","side","mid_drift","spread_in","spread_out"]
BOOK=["spread","spread_mean_60","spread_p90_60","bid_size","ask_size","imbalance","imbalance_mean_60","quote_activity_60","sign_agreement_60"]
LATENCY=100_000_000


def quote_tape(source,date):
    df=pd.read_parquet(source/(date+".parquet"))
    keep=~df.recv_ns.duplicated(keep="last")
    df=df.loc[keep].reset_index(drop=True)
    t,bid,ask,bs,az,seg=[df[k].to_numpy() for k in ["recv_ns","bid_raw","ask_raw","bid_size","ask_size","segment"]]
    return t,bid/PRICE_SCALE,ask/PRICE_SCALE,bs,az,seg


def to_tick(level):
    # The origin levels may be interpolated. Canonicalize the decimal at 1e-8 USD before snapping to broker cents.
    return float(Decimal(str(round(float(level),8))).quantize(Decimal(".01"),rounding=ROUND_HALF_EVEN))


def design(tape,date):
    t,bid,ask,bs,az,seg=tape
    start=pd.Timestamp(date,tz="UTC").value
    stamps=start+np.arange(15*60,20*3600+16*60,360,dtype=np.int64)*NS
    grid=start+np.arange(-720,20*3600+16*60,dtype=np.int64)*NS
    past=np.searchsorted(t,grid,side="right")-1
    ix=np.maximum(0,past)
    good=(past>=0)&(seg[ix]>=0)&(grid-t[ix]<=5*NS)
    mid=(bid[ix]+ask[ix])*.5
    feature=np.full((len(stamps),2,2,len(corridor_state.FEATURES)),np.nan,np.float32)
    edges=np.full((len(stamps),2,2,2),np.nan)
    book=np.full((len(stamps),len(BOOK)),np.nan,np.float32)
    for i,now in enumerate(stamps):
        k=int((now-start)//NS+720);q=ix[k]
        if not good[k]:continue
        hist=np.arange(k-59,k+1)
        if good[hist].all() and (seg[ix[hist]]==seg[q]).all():
            u=ix[hist];imb=(bs[u]-az[u])/(bs[u]+az[u]);spread=ask[u]-bid[u]
            r=np.diff(mid[hist]);agree=np.sign(r)*np.sign(imb[:-1])
            book[i]=[spread[-1],np.mean(spread),np.quantile(spread,.9),np.log1p(bs[q]),np.log1p(az[q]),
                     imb[-1],np.mean(imb),(q-u[0])/60,np.mean(agree)]
        for s,lb in enumerate(SCALES):
            sl=slice(k-lb,k+1)
            if not (good[sl].all() and (seg[ix[sl]]==seg[q]).all()):continue
            for angle in (0,1):
                lo,hi,v=corridor_state.features(mid[sl],ask[q]-bid[q],bool(angle))
                if np.isfinite(v[0]):
                    feature[i,s,angle]=v;edges[i,s,angle]=(lo,hi)
    return dict(stamps=stamps,x=feature,edges=edges,book=book)


def bracket(lo,hi,side,confirm,out):
    width=hi-lo;edge=lo if side==1 else hi
    act,dist,tgt,stop=EXITS[out]
    return np.array([side,to_tick(edge+side*.15*width),max(.01,to_tick(.12*width)) if confirm else 0.,
                     to_tick(edge+side*tgt*width),to_tick(edge-side*stop*width),540.,0.,0.])


@njit(cache=True)
def play(t,bid,ask,origin,plan,act,dist,risk,fee,latency):
    r=np.full(16,np.nan);anchor=np.searchsorted(t,origin,side="right")-1
    status,why,q,entry=base._entry(t,bid,ask,anchor,origin,plan,120*NS,latency,5*NS)
    if status!=1:
        r[0]=status;r[3]=0. if status!=2 else np.nan
        return r
    side=plan[0]
    if act==0:
        base._position(t,bid,ask,q,entry,origin,plan,latency,fee,5*NS,r);r[15]=0
    else:
        paid=ask[q] if side==1 else bid[q]
        variant=np.array([0.,0.,act,dist,np.nan,0.])
        kernel._simulate(t,bid,ask,q,origin,entry,side,paid,plan[3],plan[4],540*NS,risk,variant,latency,fee,5*NS,.01,r)
    return r


def replay(tape,frame,fee,latency):
    t,bid,ask,bs,az,seg=tape
    ends=np.r_[np.flatnonzero(seg[1:]!=seg[:-1])+1,len(t)]
    y=np.full((len(frame["stamps"]),len(ARMS),len(FIELDS)),np.nan)
    y[:,:,0]=4;y[:,:,1]=0.
    for i,origin in enumerate(frame["stamps"]):
        q=np.searchsorted(t,origin,side="right")-1
        if q<0 or seg[q]<0 or origin-t[q]>5*NS:continue
        end=ends[np.searchsorted(ends,q,side="right")]
        end=min(end,np.searchsorted(t,origin+666*NS,side="right"))
        times,bb,aa=t[q:end],bid[q:end],ask[q:end]
        for j,(sc,angle,role,mode,exit_id) in enumerate(ARMS):
            lo,hi=frame["edges"][i,sc,angle]
            if not np.isfinite(lo):continue
            side=1 if (bid[q]+ask[q])*.5<=(lo+hi)*.5 else -1
            if role:side=-side
            plan=bracket(lo,hi,side,mode,exit_id);act,dist,_,_=EXITS[exit_id]
            r=play(times,bb,aa,origin,plan,act,dist,max(.20,.25*(hi-lo)),fee,latency)
            result=y[i,j];result[:9]=r[0],r[3],r[4],r[6],r[9],r[10],r[2],r[15],side
            if r[0]==1:
                enter,leave=origin+round(r[9]),origin+round(r[10])
                enter,leave=np.searchsorted(times,[enter,leave],side="right")-1
                mid1=(bb[enter]+aa[enter])*.5;mid2=(bb[leave]+aa[leave])*.5
                result[9:]=side*(mid2-mid1),(aa[enter]-bb[enter])*.5,(aa[leave]-bb[leave])*.5
                if abs(result[9]-sum(result[10:])-fee-result[1])>1e-7:raise AssertionError("Spread/cash identity")
    return y


def build(mode,source,out,features,fee,latency_ms):
    dates=sorted(json.loads((source/"complete.json").read_text()))
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(mode=mode,source=sha256(Path(__file__)),quotes=sha256(source/"complete.json"),dates=dates,scales=SCALES,
             menu=ARMS,exits=EXITS,fee=fee,latency_ms=latency_ms,features=BOOK,fields=FIELDS,
             semantics="long buys displayed ask, liquidates bid, size positive; hypothetical top execution, no last look or reject outcomes observed")
    contract=out/"protocol.json"
    if contract.is_file() and json.loads(contract.read_text())!=json.loads(json.dumps(cfg)):raise ValueError("Contract changed")
    write_json(contract,cfg)
    for date in dates:
        dest=out/(date+".npz")
        if dest.exists():continue
        tape=quote_tape(source,date)
        if mode=="x":res=design(tape,date)
        else:
            with np.load(features/(date+".npz")) as f:
                frame={key:f[key] for key in ("stamps","edges")}
            res=dict(y=replay(tape,frame,fee,round(latency_ms*1e6)))
        tmp=dest.with_suffix(".partial")
        with tmp.open("wb") as f:np.savez_compressed(f,**res)
        tmp.replace(dest);print(mode,date,flush=True)
    write_json(out/"complete.json",{date:sha256(out/(date+".npz")) for date in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["x","y"])
    p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("--features",type=Path)
    p.add_argument("--fee",type=float,default=.20);p.add_argument("--latency-ms",type=int,default=100)
    a=p.parse_args();build(a.mode,a.source,a.out,a.features,a.fee,a.latency_ms)
