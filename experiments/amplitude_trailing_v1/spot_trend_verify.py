"""Independent raw-minute reconstruction of sampled competing outcomes and causal walls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_signal import historical_years
from .spot_trend_risk import AMBIGUOUS,CENTER,ESCAPE,GAP,INELIGIBLE,NEITHER


def direct_bounds(hist,tilted):
    n=len(hist);h=n//2;first=hist.close.to_numpy()[:h];u=h//2
    slope=(np.median(first[u:])-np.median(first[:u]))/(h/2) if tilted else 0.
    slope=np.clip(slope,-1.5*np.ptp(first)/h,1.5*np.ptp(first)/h)
    return np.quantile(first-slope*np.arange(h),[.1,.9])+slope*(n-1)


def independent_path(arr,side,edge,centre,first,second):
    # Compare two timestamps per bar (opening, unknown interior), using the prior CLOSE only to arm a break.
    signed=(arr-edge)*side;o=signed[:,0];cl=signed[:,3]
    hi=np.maximum(signed[:,1],signed[:,2]);lo=np.minimum(signed[:,1],signed[:,2])
    armed=np.r_[False,cl[:-1]<=-first];valid=np.isfinite(arr).all(1)
    cent=np.column_stack([valid&(o>=centre),valid&(hi>=centre)]).ravel()
    decline=np.column_stack([armed&valid&(o<=-second),armed&valid&(lo<=-second)]).ravel()
    unknown=np.column_stack([~valid,np.zeros(len(valid),bool)]).ravel()
    seen=np.flatnonzero(cent|decline|unknown)
    if len(seen)==0:return NEITHER,len(valid),len(valid)
    k=int(seen[0]);lo_t=k//2;hi_t=lo_t+k%2
    if unknown[k]:return GAP,lo_t,hi_t
    if cent[k] and decline[k]:return AMBIGUOUS,lo_t,hi_t
    return (CENTER if cent[k] else ESCAPE),lo_t,hi_t


def batch_path(bars,side,edge,centre,first,second,eps):
    signed=(bars-edge[:,None,None])*side[:,None,None]
    op=signed[:,:,0];cl=signed[:,:,3];mx=np.maximum(signed[:,:,1],signed[:,:,2]);mn=np.minimum(signed[:,:,1],signed[:,:,2])
    good=np.isfinite(bars).all(2);armed=np.zeros(op.shape,bool);armed[:,1:]=cl[:,:-1]<=-first[:,None]+eps
    c=centre[:,None]-eps;b=-second[:,None]+eps
    center=np.stack([good&(op>=c),good&(mx>=c)],axis=2).reshape(len(op),-1)
    escape=np.stack([good&armed&(op<=b),good&armed&(mn<=b)],axis=2).reshape(len(op),-1)
    missing=np.stack([~good,np.zeros(op.shape,bool)],axis=2).reshape(len(op),-1)
    hits=center|escape|missing;idx=np.argmax(hits,axis=1);row=np.arange(len(op));none=~hits.any(1)
    both=center[row,idx]&escape[row,idx]
    result=np.select([none,missing[row,idx],both,center[row,idx]],[NEITHER,GAP,AMBIGUOUS,CENTER],default=ESCAPE)
    return np.c_[result,np.where(none,9,idx//2),np.where(none,9,(idx+1)//2)]


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);a=p.parse_args()
    seed=np.random.default_rng(129144);n=0;classes={};worst=0.;sources=[];sens=[];all_paths=0
    for yr,raw in historical_years():
        if yr<2013:continue
        d=a.source/str(yr);x=pd.read_parquet(d/"states.parquet");z=pd.read_parquet(d/"outcomes.parquet")
        f=x[["minute","action","event","side","lookback","tilted","lower","upper","atr10","u0_w","near_wall"]].merge(z,on=["minute","action","event"],validate="1:1")
        dates={}
        for sev in ("soft","strong"):
            for _,g in f.groupby(["side",sev+"_class"]):
                pick=seed.choice(g.index,size=min(3,len(g)),replace=False)
                for ix in pick:dates[int(ix)]=True
        raw=raw.assign(minute=raw.timestamp_ms//60000).set_index("minute")
        for ix in dates:
            row=f.iloc[ix];t=int(row.minute);at=int(row.event);window=int(row.lookback);sgn=int(row.side)
            hist=raw.reindex(range(t-window,t));lo,hi=direct_bounds(hist,bool(row.tilted))
            w=hi-lo;edge=lo if sgn==1 else hi
            tr=raw.reindex(range(t-11,t));prev=tr.close.to_numpy()[:-1];h=tr.high.to_numpy()[1:];l=tr.low.to_numpy()[1:]
            atr=np.stack([h-l,abs(h-prev),abs(l-prev)]).max(0).mean()
            up=sgn*(raw.loc[at-1,"close"]-edge)/w
            values=np.array([lo,hi,atr,up]);actual=row[["lower","upper","atr10","u0_w"]].to_numpy(float)
            err=np.max(abs(values-actual));worst=max(worst,float(err))
            if err>1e-7:raise ValueError(("Reference geometry/risk",yr,t,values,actual))
            # Source bounds are IEEE-754 quantiles, whose last bits can differ across implementations.
            # Raw geometry is checked above; exact path test uses the recorded wall, plus an explicit tolerance sensitivity below.
            w=row.upper-row.lower;edge=row.lower if sgn==1 else row.upper;atr=row.atr10
            soft=(max(.25*w,.5*atr,.15),max(.5*w,atr,.35));strong=(soft[1],max(w,2*atr,.8))
            inward=sgn*(raw.loc[at-1,"close"]-edge);live=-soft[0]<inward<=.35*w
            if live!=row.near_wall:raise ValueError("Causal gate support differs")
            if not live:continue
            future=raw.reindex(range(at,at+9))[["open","high","low","close"]].to_numpy()
            for name,(first,second) in (("soft",soft),("strong",strong)):
                got=independent_path(future,sgn,edge,.5*w,first,second)
                stored=tuple(int(row[name+"_"+k]) for k in ("class","lower_min","upper_min"))
                if got!=stored:raise ValueError((yr,t,name,stored,got))
                classes[str(got[0])]=classes.get(str(got[0]),0)+1;n+=1
        live=f[f.near_wall].reset_index(drop=True);sg=live.side.to_numpy(float);width=(live.upper-live.lower).to_numpy()
        edge=np.where(sg==1,live.lower,live.upper);atr=live.atr10.to_numpy()
        early=np.maximum.reduce([.25*width,.50*atr,np.full(len(atr),.15)]);medium=np.maximum.reduce([.5*width,atr,np.full(len(atr),.35)])
        high=np.maximum.reduce([width,2*atr,np.full(len(atr),.80)])
        times=live.event.to_numpy()[:,None]+np.arange(9)
        bars=raw.reindex(times.ravel())[["open","high","low","close"]].to_numpy().reshape(len(live),9,4)
        for name,one,two in (("soft",early,medium),("strong",medium,high)):
            actual=live[[name+"_"+k for k in ("class","lower_min","upper_min")]].to_numpy()
            normal=batch_path(bars,sg,edge,width/2,one,two,0.)
            if not np.array_equal(normal,actual):raise ValueError(("All-path reference failed",yr,name,np.flatnonzero((normal!=actual).any(1))[:5]))
            rounded=batch_path(bars,sg,edge,width/2,one,two,1.e-8);diff=rounded[:,0]!=normal[:,0]
            row=dict(year=yr,severity=name,paths=len(live),label_changes=int(diff.sum()),time_or_label_changes=int((normal!=rounded).any(1).sum()),
                confirmed_exact=int((normal[:,0]==ESCAPE).sum()),confirmed_tolerance=int((rounded[:,0]==ESCAPE).sum()),
                epsilon_usd_per_oz=1.e-8);sens.append(row);all_paths+=len(live)
        sources.append(dict(year=yr,gates=len(dates),all_near=len(live),outcome_sha256=sha256(d/"outcomes.parquet")))
    pd.DataFrame(sens).to_csv(a.source/"numeric_boundary_sensitivity.csv",index=False)
    write_json(a.source/"independent_verification.json",dict(status="PASS",sampled_geometry_and_scalar_paths=n,
               all_raw_reconstructed_risk_paths=all_paths,checked_statuses=classes,
               max_absolute_feature_difference=worst,source_years=sources,code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
