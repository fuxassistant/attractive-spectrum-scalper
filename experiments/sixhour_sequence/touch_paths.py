"""After the first revisit, race symmetric continuation vs recoil on native GC quotes."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, LAT, NS
from .dataset import DayView, OUT, RES, SNAP
from .july_sensitivity import apply_recovered


RADII = (1.,3.,5.)


@njit(nogil=True)
def first_contact(t, midpoint, seg, start, stop, center):
    for k in range(start, stop):
        if seg[k]!=seg[start]:return -2
        if abs(midpoint[k]-center)<=.5+1e-8:return k
    return -1


@njit(nogil=True)
def race(data, mid, i, stamp, deadline, side, anchor, radius):
    raw,t,b,a,seg=data
    fill=stamp+LAT
    end=deadline;code=0
    stop=np.searchsorted(t,deadline,"left")
    for j in range(i,stop):
        if seg[j]!=seg[i]:return -1,-1,-1,np.nan,np.nan
        dz=side*(mid[j]-anchor)
        if dz>=radius-1e-8 or dz<=-radius+1e-8:
            end=max(t[j],stamp)
            code=1 if dz>0 else 2
            break
    if code==0:
        last=index_at(raw,t,seg,deadline-1)
        if last<i or seg[last]!=seg[i]:return -1,-1,-1,np.nan,np.nan
    j=index_at(raw,t,seg,fill)
    liquidation=max(end,fill)+LAT
    k=index_at(raw,t,seg,liquidation)
    if fill>=deadline or j<i or k<j or seg[i]!=seg[j] or seg[j]!=seg[k]:
        return code,end,-1,np.nan,np.nan
    continuation=(b[k]-a[j])/10. if side>0 else (b[j]-a[k])/10.
    recoil=(b[j]-a[k])/10. if side>0 else (b[k]-a[j])/10.
    return code,end,liquidation,continuation,recoil


@njit(nogil=True)
def route(t,mid,side,i,j,stamp,step):
    ref=mid[i];hi=lo=0.;switches=0;pos=neg=0;run=0;previous=0
    for k in range(i+1,j+1):
        z=side*(mid[k]-mid[i]);hi=max(hi,z);lo=min(lo,z)
        d=side*(mid[k]-ref)
        if abs(d)+1e-8>=step:
            # One new state per publication, even when the market jumps several nominal bricks.
            s=1 if d>0 else -1
            pos+=int(s>0);neg+=int(s<0)
            if previous and s!=previous:switches+=1
            run=run+s if s==previous else s
            previous=s;ref=mid[k]
    duration=max(.001,(t[j]-stamp)/NS)
    return hi,lo,pos,neg,run,switches,duration


def trailing(raw,t,mid,seg,j,stamp,side,window):
    k=index_at(raw,t,seg,stamp-window*NS)
    if k<0 or seg[k]!=seg[j]:return np.nan,np.nan
    sample=np.arange(stamp-window*NS,stamp+1,NS,dtype=np.int64)
    idx=np.searchsorted(t,sample,"right")-1
    px=mid[idx]
    gross=np.abs(np.diff(px)).sum()
    net=side*(px[-1]-px[0])
    return net,net/max(.05,gross)


def day_group(item):
    day,g,ep=item
    original=tape(day)
    raw,t,b,a,seg=original
    keep=np.r_[np.diff(t)!=0,True]
    # A decision at receive time sees all messages with the same publication timestamp.
    # If a gap begins inside a duplicated stamp, the following segment still prevents crossing it.
    if not keep.all():t,b,a,seg=(q[keep] for q in (t,b,a,seg))
    data=(raw,t,b,a,seg)
    mid=(a+b)/20.
    market=DayView(day,ep,original)
    if day=="2026-07-03":
        apply_recovered(market,day)
    rows=[];cases=[]
    for r in g.itertuples():
        i=index_at(raw,t,seg,r.signal)
        if i<0:raise ValueError("Unknown initial quote")
        stop=np.searchsorted(t,r.deadline,"left")
        j=first_contact(t,mid,seg,i,stop,r.center)
        if j==-1:
            last=index_at(raw,t,seg,r.deadline-1)
            if last<i or seg[last]!=seg[i]:j=-2
        value=1 if j>=0 else (0 if j==-1 else -1)
        base=dict(id=r.id,day=day,origin_stamp=r.signal,contact_state=value,
                  prior_contact=r.kind_inf,contact=int(max(r.signal,t[j])) if j>=0 else -1)
        cases.append(base.copy())
        checkpoints=[("original",i,r.signal,mid[i])]
        if j>=0:
            stamp=base["contact"];edge=r.center-r.side*.5
            checkpoints.extend([("edge",j,stamp,edge),("actual_mid",j,stamp,mid[j])])
            hi,lo,pos,neg,run,switches,dt=route(t,mid,r.side,i,j,r.signal,.5)
            displacement=r.side*(mid[j]-mid[i])
            cases[-1].update(contact_mid=float(mid[j]),edge=edge,overshoot=r.side*(mid[j]-edge),
                        contact_spread=(a[j]-b[j])/10.,route_seconds=dt,route_favorable=hi,route_adverse=-lo,
                        forward_steps=pos,back_steps=neg,consecutive_steps=run,route_switches=switches,
                        route_step_eff=(pos-neg)/max(1,pos+neg),route_usd_per_min=60*displacement/dt,
                        contact_minutes=(r.deadline-stamp)/(60*NS))
            for sec in [10,60]:
                drift,eff=trailing(raw,t,mid,seg,j,stamp,r.side,sec)
                cases[-1].update({f"drift{sec}":drift,f"eff{sec}":eff})
            snap,lanes=market.encode(stamp,r.center,r.side,mid[j])
            cases[-1].update({"touch_"+c:v for c,v in zip(SNAP,snap)})
            cases[-1].update(touch_renko_count=lanes[0][1],touch_clock_count=lanes[1][1])
        for anchor,k,stamp,ref in checkpoints:
            for radius in RADII:
                status,cross,end,continuation,recoil=race(data,mid,k,stamp,r.deadline,r.side,ref,radius)
                rows.append(dict(id=r.id,day=day,anchor=anchor,radius=int(radius),signal=stamp,
                                 status=int(status),cross=int(cross),end=int(end),
                                 continuation=continuation,recoil=recoil))
    return cases,rows


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet")
    old=pd.read_parquet(RES/"session_poi_profile/episodes.parquet")
    if "bank" in old:
        old=old[old.bank.eq("clock")]
    new=pd.read_parquet(RES/"sixhour_forward/inputs/contact_stream.parquet")
    ep=pd.concat([old,new[new.bank.eq("clock")]],ignore_index=True)
    groups=((d,g,ep[ep.day.eq(d)]) for d,g in f.groupby("day",sort=False))
    cases=[];rows=[]
    with ThreadPoolExecutor(2) as pool:
        for k,(cs,rs) in enumerate(pool.map(day_group,groups)):
            cases.extend(cs);rows.extend(rs)
            if k%50==0:print("native days",k+1,flush=True)
    q=pd.DataFrame(cases);p=pd.DataFrame(rows)
    q.to_parquet(OUT/"touch_prefixes.parquet",index=False)
    p.to_parquet(OUT/"touch_races.parquet",index=False)
    receipt=dict(originals=len(q),contact_states=q.contact_state.value_counts().to_dict(),races=len(p),
        archived_disagreements=int(((q.contact_state.ge(0))&q.prior_contact.ge(0)&q.contact_state.ne(q.prior_contact)).sum()),
        archived_unknown_but_physical_known=int((q.prior_contact.lt(0)&q.contact_state.ge(0)).sum()))
    (OUT/"touch_paths_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":run()
