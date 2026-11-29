"""For an already open position, compare closing on contact against the next visible POI."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.build import catalog,eligible_births,read_births,select_poi
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.poi_reversal_cost.build import OUT as BASE,PARENT

OUT=Path(__file__).resolve().parents[2]/"research_results/sixhour_exit"
ARMS=("close","next","trail","half","reserve","add","shift","fixed")


@njit(nogil=True)
def simulate(data,signal,contact,deadline,side,center,target,gap,trailing):
    raw,t,b,a,seg=data
    fill=signal+LAT
    start=index_at(raw,t,seg,fill)
    j=index_at(raw,t,seg,contact)
    if start<0 or j<start or seg[start]!=seg[j]:
        return np.nan,-1,-1,np.nan,-1
    paid=side*(a[start] if side>0 else b[start])/10.
    decision_mark=side*(b[j] if side>0 else a[j])/10.
    initial=decision_mark-paid
    floor=max(paid+.5*initial,decision_mark-gap)
    trigger=deadline
    reason=0
    add_fill=-1
    add_px=np.nan
    if initial<=0 or not np.isfinite(target):
        trigger,reason=contact,3
    else:
        for k in range(j,np.searchsorted(t,deadline)):
            if seg[k]!=seg[j]: return np.nan,-1,-1,np.nan,add_fill
            mark=side*(b[k] if side>0 else a[k])/10.
            stamp=max(contact,t[k])
            if mark<=floor+1e-8:
                trigger,reason=stamp,2
                break
            if mark>=side*target-1e-8:
                trigger,reason=stamp,1
                break
            if trailing: floor=max(floor,mark-gap)
            spread=(a[k]-b[k])/10.
            entry_mark=side*(a[k] if side>0 else b[k])/10.
            if (add_fill<0 and mark>=side*center+.5+spread
                    and 2*floor-paid-entry_mark>=spread and stamp+LAT<deadline):
                add_fill=stamp+LAT
                ai=index_at(raw,t,seg,add_fill)
                if ai>=0 and seg[ai]==seg[j]:
                    add_px=side*(a[ai] if side>0 else b[ai])/10.
    end=trigger+LAT
    ix=index_at(raw,t,seg,end)
    if ix<j or seg[ix]!=seg[j]: return np.nan,-1,-1,np.nan,add_fill
    out=side*(b[ix] if side>0 else a[ix])/10.
    assert add_fill<0 or add_fill<=end
    margin=(out-add_px) if add_fill>=0 else 0.
    return out-paid,end,reason,margin,add_fill


def make_day(day,part,births):
    bday=eligible_births(day,part.symbol.iloc[0],births)
    data=tape(day); raw,t,b,a,seg=data
    mid=(a+b)/20.
    rows=[]
    for r in part.itertuples():
        default=dict(id=r.id,day=day,split=r.split,side=r.side,cap=r.cap,signal=r.signal,
            kind=r.kind,clock=r.clock,prob=r.prob,center=r.center,deadline=r.deadline_ns,
            close=r.pnl,close_end=r.end,base_status=r.status,contact=-1,add_fill=-1,published=-1)
        for arm in ARMS[1:]:
            weight=.5 if arm in ("reserve","add") else 1.
            default[arm]=weight*r.pnl
            default[arm+"_end"]=r.end
        if r.status!=1:
            rows.append(default)
            continue
        contact=r.end-LAT
        i=index_at(raw,t,seg,r.signal+LAT); j=index_at(raw,t,seg,contact)
        assert i>=0 and j>=i and seg[j]==seg[i]
        paid=(a[i] if r.side==1 else b[i])/10.
        px=(b[j] if r.side==1 else a[j])/10.
        gain=r.side*(px-paid)
        spread=(a[j]-b[j])/10.
        # Use supported completed trailing windows and mark-to-market of the open leg.
        features={}
        scale=np.nan
        for sec in (5,30,120,300):
            lo=index_at(raw,t,seg,contact-sec*NS)
            if lo<0 or seg[lo]!=seg[j]: continue
            sample=mid[np.searchsorted(t,contact-np.arange(sec,-1,-1)*NS,"right")-1]
            move=(sample[-1]-sample[0])*r.side
            delta=np.diff(sample)
            features["range"+str(sec)]=np.ptp(sample)
            features["eff"+str(sec)]=move/max(.05,np.abs(delta).sum())
            features["move"+str(sec)]=move
            if sec==300: scale=float(np.median([np.ptp(sample[k:k+61]) for k in range(0,300,60)]))
        cap_gap=max(.5,2*spread,scale if np.isfinite(scale) else .5)
        visible=bday[(bday.bin*.5-r.center).abs()>1.+1e-8]
        nxt,clear,pub,origin,support=select_poi(visible,"clock",contact,px,r.side,max(spread,.5))
        shifted,*_=select_poi(visible,"shift",contact,px,r.side,max(spread,.5))
        hi=r.side*((b[i:j+1]/10. if r.side==1 else a[i:j+1]/10.)-paid)
        default.update(contact=contact,entry_px=paid,decision_mark=px,gain=gain,giveback=hi.max()-gain,
            mae=max(-hi.min(),0.),elapsed=(contact-r.signal)/NS,spread=spread,scale=scale,gap=cap_gap,
            distance=clear,target=nxt,published=pub,target_source=origin,target_days=support,
            target_age=(contact-pub)/60e9 if pub>=0 else np.nan,remaining=(r.deadline_ns-contact)/60e9,**features)
        targets={"next":(nxt,False),"trail":(nxt,True),"shift":(shifted,False),
                 "fixed":(px+r.side*2.,False)}
        for arm,(goal,trailing) in targets.items():
            cash,end,reason,extra,add_fill=simulate(data,r.signal,contact,r.deadline_ns,r.side,r.center,goal,cap_gap,trailing)
            default[arm],default[arm+"_end"]=cash,end
            default[arm+"_reason"]=reason
            if arm=="trail":
                default.update(half=(r.pnl+cash)/2.,half_end=max(r.end,end) if np.isfinite(cash) else -1,
                    reserve=cash/2.,reserve_end=end,add=(cash+extra)/2.,add_end=end,add_fill=add_fill)
        rows.append(default)
    return rows


def load_entries():
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","center","symbol","deadline_ns","clock","kind"])
    entries=pd.read_parquet(BASE/"contact_orders.parquet").query("radius==4 and (cap==4 or cap>20)")
    p=pd.read_parquet(BASE/"predictions.parquet").query("model=='geometry'")[["id","prob"]]
    sides=pd.read_parquet(BASE/"signals.parquet",columns=["id","bank","radius","mode","side"]).query(
        "bank=='clock' and radius==4 and mode=='turn2'")[["id","side"]]
    return (entries.merge(events,left_on="id",right_on="event_id",validate="many_to_one")
            .merge(p,on="id",validate="many_to_one").merge(sides,on="id",validate="many_to_one"))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    entries=load_entries()
    births=read_births(catalog())
    packed=[]
    with ThreadPoolExecutor(2) as pool:
        for n,rows in enumerate(pool.map(lambda pair:make_day(*pair,births),entries.groupby("day")),1):
            packed.extend(rows)
            if n%50==0: print(n,flush=True)
    f=pd.DataFrame(packed)
    for col in ["signal","contact","add_fill",*[a+"_end" for a in ARMS]]:
        assert pd.api.types.is_integer_dtype(f[col].dtype),col
    assert (f.loc[f.published.ge(0),"published"]<=f.loc[f.published.ge(0),"contact"]).all()
    f.to_parquet(OUT/"paths.parquet",index=False)


if __name__=="__main__":
    run()
