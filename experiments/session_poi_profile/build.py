"""Repeated tests of frozen GC zones and hypothetical executable actions."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit

from experiments.poi_return_trend.events import OUT as BASE, NS
from experiments.poi_return_trend.delayed_entry import search
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, LAT

OUT=BASE.parent/"session_poi_profile"
MIN=60*NS
PHASES=("Asia","London","Overlap","NY")


def boundaries(day):
    def ts(hm,tz):
        return pd.Timestamp(day+" "+hm,tz=tz).value
    return np.array([ts("00:00","UTC"),ts("08:00","Europe/London"),ts("08:20","America/New_York"),
                     ts("16:00","Europe/London"),ts("16:00","America/New_York")],dtype=np.int64)


@njit(cache=True,nogil=True)
def cycles(t,mid,seg,i,end,start,center):
    records=[]
    side=1 if mid[i]<center else -1
    touch=out=-1
    peak=0.
    prior_peak=older_peak=np.nan
    last_depart=older_depart=0
    for j in range(i,end):
        if seg[j]!=seg[i]:
            break
        z=mid[j]-center
        if touch<0:
            if abs(z)<=.5+1e-8:
                touch=j
                if out>=0:
                    older_peak,prior_peak=prior_peak,peak
                    peak=0.
                records.append((j,0,side,prior_peak,older_peak,last_depart,older_depart))
            elif z*side>.5+1e-8:
                break
            else:
                peak=max(peak,abs(z))
        elif abs(z)>=2.-1e-8:
            dep=1 if z>0 else -1
            records.append((j,1,dep,prior_peak,older_peak,last_depart,older_depart))
            touch,out=-1,j
            older_depart,last_depart=last_depart,dep
            side=-dep
            peak=abs(z)
    return records


def segment_shape(data,mid,start,end):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,start)
    if i<0 and start%int(86400*NS)==0:
        i=t.searchsorted(start)
        while i<len(t) and t[i]<=start+15*NS and seg[i]<0:
            i+=1
        if i>=len(t) or t[i]>start+15*NS or seg[i]<0:
            i=-1
    j=index_at(raw,t,seg,end)
    if i<0 or j<i or seg[j]!=seg[i]:
        return (np.nan,)*3
    displacement=mid[j]-mid[i]
    width=np.ptp(mid[i:j+1])
    return displacement,width,displacement/max(.1,width)


def day_run(g):
    day=g.day.iloc[0]
    data=tape(day)
    raw,t,b,a,seg=data
    mid=(a+b)/20.
    clock=boundaries(day)
    shapes=[segment_shape(data,mid,start,stop-1) for start,stop in zip(clock[:-1],clock[1:])]
    day_summary=dict(day=day,symbol=g.symbol.iloc[0],split=g.split.iloc[0])
    for phase,shape in zip(PHASES,shapes):
        for name,value in zip(("move","range","eff"),shape):
            day_summary[phase+"_"+name]=value
    rows=[]
    for level in g.itertuples():
        i=index_at(raw,t,seg,level.origin_ns)
        end=t.searchsorted(level.deadline_ns,"left")
        events=cycles(t,mid,seg,i,end,level.origin_ns,level.center)
        touches=0
        for j,depart,side,peak,old_peak,last,older in events:
            stamp=int(max(level.origin_ns,t[j]))
            if stamp+LAT>=level.deadline_ns:
                continue
            phase=int(clock.searchsorted(stamp,"right")-1)
            stage="leave" if depart else "touch"
            touches+=int(not depart)
            # side is the approach direction at touch, the actual exit side at departure.
            r=dict(id=f"{level.event_id}_{stage}_{touches}",origin=level.event_id,day=day,
                split=level.split,symbol=level.symbol,phase=PHASES[phase],stage=stage,side=side,
                ns=stamp,deadline=level.deadline_ns,center=level.center,kind=level.kind,n=touches,
                delay_sig=-1,delay_end=-1,wide_end=-1,add_end=-1,
                previous_peak=peak,older_peak=old_peak,same_face=(last==older and last!=0),
                last_side=last,remaining=(level.deadline_ns-stamp)/MIN,spread=(a[j]-b[j])/10.,
                offset=side*(mid[j]-level.center),prior_visits=level.prior_60m_visits)
            # A running range and change over supported trailing minutes.
            for mins in (5,30):
                k=index_at(raw,t,seg,stamp-mins*MIN)
                ok=k>=0 and seg[k]==seg[j]
                r[f"move{mins}"]=mid[j]-mid[k] if ok else np.nan
                r[f"range{mins}"]=np.ptp(mid[k:j+1]) if ok else np.nan
            for k,name in enumerate(PHASES):
                for col,val in zip(("move","range","eff"),shapes[k]):
                    r[name+"_"+col]=val if k<phase else np.nan
            # Return/bounce points opposite the observed side. Push is through/away.
            for action,direction in (("fade",-side),("push",side)):
                target=(level.center+direction*2 if not depart else
                        mid[j]+direction*(abs(mid[j]-level.center)-.5))
                stop=level.center-direction*2 if not depart else None
                for arm,goal in [(action,target),(action+"4",level.center+direction*4 if not depart
                                                  else mid[j]+direction*4)]:
                    y=evaluate_arm(data,stamp,direction,level.deadline_ns,target=goal,stop=stop)
                    r[arm],r[arm+"_end"]=y["pnl"],y["exit_ns"]
                    if arm==action:
                        r[arm+"_status"]=y["status"]
                        r[arm+"_sig"]=stamp
                        if action=="fade":
                            fade=y
                if action=="fade" and depart:
                    trigger,reason=search(*data,stamp,level.deadline_ns,direction,round(target*20),20,1,True)
                    r["delay_sig"]=trigger
                    if trigger>=0 and trigger+LAT<level.deadline_ns:
                        dy=evaluate_arm(data,trigger,direction,level.deadline_ns,target=target,stop=fade["stop_px"])
                        r["delay"],r["delay_end"]=dy["pnl"],dy["exit_ns"]
                    else:
                        r["delay"],r["delay_end"]=0.,-1
                        r["delay_sig"]=-1
                    wide=evaluate_arm(data,stamp,direction,level.deadline_ns,target=target,stop_distance=4.)
                    add=0.
                    if fade["status"]=="STOP" and (wide["trigger_ns"]<0 or fade["trigger_ns"]<wide["trigger_ns"]):
                        ix=index_at(raw,t,seg,fade["exit_ns"])
                        if ix<0:
                            raise ValueError("unavailable extra fill")
                        add=direction*(wide["exit_px"]-(a[ix] if direction==1 else b[ix])/10.)
                    r["wide"],r["wide_end"]=wide["pnl"],wide["exit_ns"]
                    r["add"],r["add_end"]=wide["pnl"]+add,wide["exit_ns"]
                    r["extra_leg"]=add
            rows.append(r)
    return rows,day_summary


def run():
    e=pd.read_parquet(BASE/"events.parquet").query("bank=='clock'")
    rows,days=[],[]
    with ThreadPoolExecutor(3) as pool:
        for i,(block,day) in enumerate(pool.map(day_run,(g for _,g in e.groupby("day"))),1):
            rows.extend(block)
            days.append(day)
            if i%50==0: print(i,len(rows),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    f=pd.DataFrame(rows).sort_values(["ns","id"]).reset_index(drop=True)
    assert f.id.is_unique
    f.to_parquet(OUT/"episodes.parquet",index=False)
    pd.DataFrame(days).to_csv(OUT/"sessions.csv",index=False)


if __name__=="__main__":
    run()
