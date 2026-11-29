"""Reconstruct first visits, executable risks and decisions from the same quote stream."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS, LAT, index_at
from experiments.poi_return_trend.events import OUT as PARENT
from .replay import NAMES, detect, runner, basket, extension

OUT=PARENT.parent/"poi_reversal_cost"
CAPS=(1,2,4,8,12,np.inf)


def marks(data,start,until,side,record):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,start+LAT)
    j=index_at(raw,t,seg,until)
    before=index_at(raw,t,seg,start)
    if min(i,j,before)<0 or j<i or seg[i]!=seg[j] or seg[i]!=seg[before] or until<start+LAT:
        return
    entry=(a[i] if side==1 else b[i])/10.
    prices=(b[i:j+1] if side==1 else a[i:j+1])/10.
    record["mae"]=max(0.,-np.min(side*(prices-entry)))
    record["mark"]=side*(prices[-1]-entry)


def decisions(data,row,signal,j,peak,dt,eff,radius,mode,mid):
    raw,t,b,a,seg=data
    side=-row.depart_side
    goal=row.center-side*.5
    structural=row.center-side*(peak+.5)
    sec=index_at(raw,t,seg,signal-30*NS)
    base=dict(id=row.event_id,day=row.day,split=row.split,bank=row.bank,kind=row.kind,
        clock=row.clock,side=side,radius=radius,mode=mode,signal=signal,peak=peak,
        remain=side*(goal-mid[j]),spread=(a[j]-b[j])/10.,seconds=dt,eff=eff,
        spread_change=np.nan,flips=np.nan,range30=np.nan,drift30=np.nan,
        minutes=(row.deadline_ns-signal)/(60*NS),prior_visits=row.prior_60m_visits,
        returns=1. if row.return_status=="RETURN" else (0. if row.return_status=="NO_RETURN" else np.nan))
    if sec>=0 and seg[sec]==seg[j]:
        v=mid[t.searchsorted(signal-np.arange(30,-1,-1,dtype=np.int64)*NS,"right")-1]
        steps=np.diff(v); nz=steps[steps!=0]
        base.update(spread_change=((a[j]-b[j])-(a[sec]-b[sec]))/10.,flips=np.sum(nz[1:]*nz[:-1]<0),
                    range30=np.ptp(v),drift30=side*(v[-1]-v[0]))
    fixed=evaluate_arm(data,signal,side,row.deadline_ns,target=goal,stop=structural)
    fill=index_at(raw,t,seg,signal+LAT)
    base["buy_or_sell"]=fixed["entry_px"]
    base["liquidation"]=(b[fill] if side==1 else a[fill])/10. if fill>=0 and seg[fill]==seg[j] else np.nan
    base.update(lip=fixed["pnl"],lip_end=fixed["exit_ns"],lip_take=float(fixed["status"]=="TAKE") if fixed["known"] else np.nan)
    for name,stop in [("trail",structural),("common",fixed["entry_px"]-side*4)]:
        _,paid,trigger,end,out,reason=runner(data,signal,side,row.deadline_ns,stop,goal,2.)
        base[name]=side*(out-paid)
        base[name+"_end"]=end
        base[name+"_trigger"]=trigger
        base[name+"_reason"]=reason
        if name=="common":
            for ladder,label in [(-1,"average"),(1,"pyramid")]:
                legs,cash=basket(data,signal,trigger,end,side,paid,out,ladder)
                base[label]=cash
                base[label+"_legs"]=legs
                base[label+"_end"]=end
    return base


def one_day(frame):
    data=tape(frame.day.iloc[0])
    raw,t,b,a,seg=data
    mid=(b+a)/20.
    risk_rows=[]; signals=[]; caps=[]
    for r in frame.itertuples():
        start=int(r.depart_ns)
        side=-r.depart_side
        i=index_at(raw,t,seg,start)
        end=int(t.searchsorted(r.deadline_ns,"left"))
        z=r.depart_side*(mid[i:end]-r.center)
        info=dict(id=r.event_id,day=r.day,split=r.split,bank=r.bank,kind=r.kind,signal=start,
                  status=r.return_status,wait_min=(r.return_ns-start)/(60*NS) if r.return_ns>=0 else np.nan,
                  max_on_return=r.return_max_excursion)
        known=r.return_status in ("RETURN","NO_RETURN")
        if known:
            until=r.return_ns if r.return_ns>=0 else r.deadline_ns-1
            marks(data,start,until,side,info)
        if r.return_ns>=0:
            ret=index_at(raw,t,seg,r.return_ns)
            last=index_at(raw,t,seg,r.deadline_ns-1)
            move,full=extension(t[i:end],z,seg[i:end],ret-i,len(z),last>=ret and seg[last]==seg[ret])
            for d in (2,4,8):
                info["beyond"+str(d)]=1. if move>=d-1e-8 else (0. if full else np.nan)
        risk_rows.append(info)
        if start+LAT>=r.deadline_ns:
            continue
        if r.bank=="clock":
            for cap in CAPS:
                out=evaluate_arm(data,start,side,r.deadline_ns,target=r.center-side*.5,stop_distance=cap)
                caps.append(dict(id=r.event_id,day=r.day,split=r.split,signal=start,cap=cap,
                    eventual=r.return_status,pnl=out["pnl"],end=out["exit_ns"],status=out["status"]))
        for radius in (2,4,8):
            ix,peaks,elapsed,eff=detect(t[i:end],z,seg[i:end],0,len(z),start,radius)
            for k in np.flatnonzero(ix>=0):
                j=i+ix[k]
                stamp=max(start,t[j])
                if stamp+LAT>=r.deadline_ns:
                    continue
                rec=decisions(data,r,stamp,j,peaks[k],elapsed[k],eff[k],radius,NAMES[k],mid)
                signals.append(rec)
    return risk_rows,signals,caps


def run():
    events=pd.read_parquet(PARENT/"events.parquet").query("depart_ns>=0")
    risks=[]; signals=[]; caps=[]
    with ThreadPoolExecutor(3) as pool:
        for count,(r,s,c) in enumerate(pool.map(one_day,(g for _,g in events.groupby("day"))),1):
            risks.extend(r); signals.extend(s); caps.extend(c)
            if count%50==0: print("days",count,flush=True)
    OUT.mkdir(exist_ok=True)
    for rows,name in [(risks,"risk"),(signals,"signals"),(caps,"caps")]:
        pd.DataFrame(rows).to_parquet(OUT/(name+".parquet"),index=False)


if __name__=="__main__":
    run()
