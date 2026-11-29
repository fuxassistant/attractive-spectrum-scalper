"""Causal gold actions at the earliest already-observed M1 entry signal, pre-2023 only."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numba import njit

from .build import HERE,sha256,write_json
from .spot_bars import FEATURES,MENU,RESULT,SOURCE,zone
from .spot_learn import read_year

SIGNAL_COLS=["signal_step","old_from_trigger","penetration","close_from_trigger","signed_body","signed_ext_up",
             "signed_ext_down","bar_range_w","inside_wall","tick_activity_5"]
PLAN_COLS=["side","far","lookback","tilted","inset","confirmation","target_w","stop_w","max_hold","activation","trail_width"]


def historical_years():
    # First ISO column establishes the year before any OHLC after the study is decoded.
    with ZipFile(SOURCE) as z,z.open("xauusd_m1_full.csv") as stream:
        header=stream.readline();cache=io.BytesIO();cache.write(header);current=None
        for line in stream:
            year=int(line[:4])
            if year>=2023:break
            if current is not None and year!=current:
                cache.seek(0);yield current,pd.read_csv(cache,usecols=["timestamp_ms","open","high","low","close","tick_volume"])
                cache=io.BytesIO();cache.write(header)
            cache.write(line);current=year
        if current is not None:
            cache.seek(0);yield current,pd.read_csv(cache,usecols=["timestamp_ms","open","high","low","close","tick_volume"])


@njit(cache=True)
def first_gate(bars,points):
    nf=len(points);gate=np.full(nf,-2,np.int8);sides=np.zeros((nf,108),np.int8)
    bounds=np.full((nf,6,2),np.nan)
    for n in range(nf):
        t=points[n];previous=bars[t-1,3];found=False
        for gi in range(6):
            look=(12,24,48)[gi//2];hist=bars[t-look:t]
            if not np.isfinite(hist[:,0]).all():continue
            lo,hi,z=zone(hist,gi%2==1)
            if not np.isfinite(z[0]):continue
            bounds[n,gi,0]=lo;bounds[n,gi,1]=hi;found=True
        if not found:continue
        gate[n]=0 # Both bars can positively establish no trigger; missing observation overrides.
        last=previous
        for step in range(2):
            bar=bars[t+step]
            if not np.isfinite(bar[0]):
                gate[n]=-1;break
            any_=False
            for gi in range(6):
                lo,hi=bounds[n,gi]
                if not np.isfinite(lo):continue
                w=hi-lo
                near=1 if previous<=(lo+hi)*.5 else -1
                for k in range(6):
                    first=0;both=False
                    for side in (1,-1):
                        edge=lo if side==1 else hi
                        trig=edge+side*MENU[k,0]*w
                        extreme=bar[2] if side==1 else bar[1]
                        if (side*(last-trig)>0 and side*(extreme-trig)<=0 and
                            (MENU[k,1]==0 or side*(bar[3]-trig)>=MENU[k,1]*w)):
                            role=0 if side==near else 1
                            sides[n,gi*18+k*3+role]=side;any_=True
                            if first:both=True
                            first=side
                    if first and not both:sides[n,gi*18+k*3+2]=first
            if any_:
                gate[n]=step+1;break
            last=bar[3]
    return gate,sides,bounds


def align_bars(raw,m):
    mins=raw.timestamp_ms.to_numpy()//60000
    if np.any(np.diff(mins)<=0):raise ValueError("Source time order")
    start=min(mins.min(),m.min())-50;end=max(mins.max(),m.max())+13
    bars=np.full((int(end-start+1),5),np.nan)
    bars[mins-start]=raw[["open","high","low","close","tick_volume"]].to_numpy()
    return bars,m-start


def build_year(raw,m,x,y,folder,year):
    bars,pts=align_bars(raw,m);gate,sides,bounds=first_gate(bars,pts)
    # Compare prefix geometry to the independently saved annual organizer, including missing masks.
    base=x.reshape(len(m),6,len(FEATURES));ok=np.isfinite(base).all(2)
    if not np.array_equal(np.isfinite(bounds[:,:,0]),ok):raise ValueError("M1 geometry validity mismatch")
    if not np.allclose((bounds[:,:,1]-bounds[:,:,0])[ok],base[:,:,0][ok],rtol=1e-6,atol=2e-5):raise ValueError("M1 geometry width mismatch")
    where,arm=np.where(sides!=0);g=arm//18;tactic=(arm%18)//3;role=arm%3
    yp=y.reshape(len(m),108,12);outcomes=yp[where,arm];side=sides[where,arm];step=gate[where]
    # Coupling of observed triggers to old policy outcomes is checked AFTER the trigger pass.
    if not np.all(np.isin(outcomes[:,0],[1,2])):raise ValueError("An observed trigger maps to a known empty plan")
    fill=np.isfinite(outcomes[:,4])
    if not np.array_equal(outcomes[fill,4],step[fill]) or not np.array_equal(outcomes[fill,6],side[fill]):
        raise ValueError("Future fill offset/side contradicted independent observed signal")
    use=role<2;oi=m[where];event_minute=oi+step
    # OCO does not add a new controllable plan once a side signal has actually been observed.
    for r in (0,1):
        both=(role==2)&(sides[where,arm-2+r]==side)
        if both.any():
            original=yp[where[both],arm[both]].copy();directional=yp[where[both],arm[both]-2+r].copy()
            # When the next open is missing, the original OCO row has no realized side
            # whereas its single-side source still stores the intended side.
            no_open=(original[:,0]==2)&(directional[:,0]==2)&~np.isfinite(original[:,4])&~np.isfinite(directional[:,4])
            original[no_open,6]=directional[no_open,6]
            if not np.allclose(original,directional,equal_nan=True):raise ValueError("OCO and signaled directional duplicate differ")
    where,arm,g,tactic,role,side,step,oi,event_minute=(v[use] for v in (where,arm,g,tactic,role,side,step,oi,event_minute))
    # Use only the triggering bar and earlier complete bars, after the stored origin.
    loc=pts[where]+step-1;b=bars[loc];old=bars[loc-1,3];lo=bounds[where,g,0];hi=bounds[where,g,1];w=hi-lo
    edge=np.where(side==1,lo,hi);trigger=edge+side*MENU[tactic,0]*w
    extreme=np.where(side==1,b[:,2],b[:,1]);fav=np.where(side==1,b[:,1],b[:,2])
    base_volume=np.column_stack([bars[loc-k,4] for k in range(1,6)]).mean(axis=1)
    sig=np.column_stack([step,side*(old-trigger)/w,side*(trigger-extreme)/w,side*(b[:,3]-trigger)/w,
         side*(b[:,3]-b[:,0])/w,side*(fav-b[:,0])/w,side*(b[:,0]-extreme)/w,
         (b[:,1]-b[:,2])/w,side*(b[:,3]-edge)/w,b[:,4]/np.maximum(1.,base_volume)])
    if not np.isfinite(sig).all():raise ValueError("Unknown causal signal features")
    plan=np.column_stack([side,role,np.asarray([12,24,48])[g//2],g%2,MENU[tactic]])
    f=pd.DataFrame(np.column_stack([base[where,g],sig,plan]).astype("f4"),columns=FEATURES+SIGNAL_COLS+PLAN_COLS)
    f.insert(0,"action",arm.astype(np.int16));f.insert(0,"event_minute",event_minute.astype(np.int64))
    f.insert(0,"minute",oi.astype(np.int64))
    post=pd.DataFrame(yp[where,arm],columns=RESULT)
    post.insert(0,"action",arm.astype(np.int16));post.insert(0,"minute",oi.astype(np.int64))
    slots=pd.DataFrame(dict(minute=m,prefix_geometries=ok.sum(1).astype("int8"),gate=gate,
                       source_signals=(sides!=0).sum(1),distinct_actions=(sides.reshape(len(m),36,3)[:,:,:2]!=0).sum((1,2))))
    folder.mkdir(exist_ok=True)
    f.to_parquet(folder/"states.parquet",index=False,compression="zstd");post.to_parquet(folder/"outcomes.parquet",index=False,compression="zstd")
    slots.to_parquet(folder/"slots.parquet",index=False)
    note=dict(year=year,slots=len(m),active=int((gate>0).sum()),unobserved=int((gate==-1).sum()),
            unsupported=int((gate==-2).sum()),source_signals=len(fill),actions=len(post),
            filled=int((post.status==1).sum()),censored=int((post.status==2).sum()),
            x_sha256=sha256(folder/"states.parquet"),y_sha256=sha256(folder/"outcomes.parquet"),slot_sha256=sha256(folder/"slots.parquet"))
    write_json(folder/"complete.json",note);return note


def main():
    p=argparse.ArgumentParser();p.add_argument("tapes",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);proto=json.loads((HERE/"spot_signal_protocol.json").read_text())
    identity=dict(cfg=proto,source_sha256=sha256(Path(__file__)),tape_sha256=sha256(a.tapes/"protocol.json"))
    if (a.out/"protocol.json").exists() and json.loads((a.out/"protocol.json").read_text())!=identity:raise ValueError("Changed post-signal study")
    write_json(a.out/"protocol.json",identity);notes=[]
    for year,raw in historical_years():
        out=a.out/str(year)
        if (out/"complete.json").exists():notes.append(json.loads((out/"complete.json").read_text()));continue
        m,x,y,_=read_year(a.tapes,year,"fit");notes.append(build_year(raw,m,x,y,out,year))
        print("Observed signal",year,notes[-1]["active"],flush=True)
    write_json(a.out/"complete.json",dict(status="PRE_2023_SIGNAL_STATES",days=notes,
               source_archive_sha256=sha256(SOURCE),year_tapes_sha256=sha256(a.tapes/"complete.json")))


if __name__=="__main__":main()
