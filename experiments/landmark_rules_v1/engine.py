"""One-contract GC quote-reference games at frozen contextual landmarks, 9m UTC grid."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

SECOND = 1_000_000_000
SPAN = 540
FEE = .30  # USD/oz per completed round trip; consistent with POI/GC historical research.
OUT = Path("research_results/landmark_rules_v1")


@dataclass(frozen=True)
class Rule:
    name: str
    band: float
    confirmation: bool
    exit_fraction: float
    stop_buffer: float
    hold_s: int
    flip: bool = False
    lock: bool = False


RULES = (
    Rule("WAIT",0,False,0,0,0),
    Rule("center12",.12,False,.50,.12,120),
    Rule("center22",.22,False,.50,.12,120),
    Rule("confirm22",.22,True,.50,.12,120),
    Rule("far22",.22,False,.78,.12,240),
    Rule("turn22",.22,False,.78,.12,240,flip=True),
    Rule("protect22",.22,False,.78,.12,240,lock=True),
)
REASONS=("stop","target","timeout","deadline","break")
FIELDS=("side","entry_signal","entry_fill","exit_signal","exit_fill","entry_price","exit_price",
        "gross","net","gross_mid","reason","stop_updates")


@njit(cache=True)
def structure(mid,good,lo,hi):
    """First resolved race: complete a 20%-80%-20% rotation (either direction) vs 20% break."""
    width=hi-lo
    previous=rotations=0
    minutes=0
    escaped=0
    label=np.nan
    for i in range(len(mid)):
        if not good[i]:
            break
        minutes+=1
        pos=(mid[i]-lo)/width
        if pos<-.2 or pos>1.2:
            escaped=1 if pos>1.2 else -1
            if np.isnan(label):
                label=0.
            break
        zone=1 if pos<=.20 else (-1 if pos>=.8 else 0)
        if zone:
            if previous==-zone:
                rotations+=1
            previous=zone
            if rotations>=2:
                label=1.
    if minutes==SPAN and np.isnan(label):
        label=0.
    return label,rotations,escaped,minutes


@njit(cache=True)
def simulate(bid,ask,mid,good,lo,hi,band,confirm,exit_fraction,buffer,hold_s,flip,lock,
             forced_time=-1,forced_side=0):
    """One decision on known row j, next quote-row j+1. At most four completed legs."""
    width=hi-lo
    trades=np.empty((4,12))
    n=side=armed=losses=amends=0
    expires=entered=trigger=-1
    stop=target=paid=float("nan")
    for j in range(SPAN-1):
        if not good[j]:
            return trades[:n],int(side!=0)
        pos=(mid[j]-lo)/width
        wall=1 if -.12<pos<=band else (-1 if 1-band<=pos<1.12 else 0)
        if side==0:
            if pos<=-.20 or pos>=1.20 or j>=SPAN-2:
                break
            if forced_time>=0:
                action=forced_side if j==forced_time else 0
            elif confirm:
                action=0
                if wall:
                    armed=wall
                    expires=j+12
                elif j<=expires and ((armed==1 and band<pos<.46) or (armed==-1 and .54<pos<1-band)):
                    action=armed
                    armed=0
            else:
                action=wall
            if action:
                if not good[j+1]:
                    return trades[:n],1
                side=action
                entered=j+1
                trigger=j
                paid=ask[entered] if side==1 else bid[entered]
                stop=(lo-buffer*width) if side==1 else (hi+buffer*width)
                target=(lo+width*exit_fraction) if side==1 else (hi-width*exit_fraction)
                amends=0
            continue
        mark=bid[j] if side==1 else ask[j]
        gross=side*(mark-paid)
        reason=-1
        if side*(mark-stop)<=0:
            reason=0
        elif j>=SPAN-2:
            reason=3
        elif pos<=-.20 or pos>=1.20:
            reason=4
        elif (flip and wall==-side) or (not flip and side*(mark-target)>=0):
            reason=1
        elif j-entered>=hold_s:
            reason=2
        elif lock and gross-FEE>=.25*width:
            new=paid+side*(FEE+.5*(gross-FEE))
            if side*(new-stop)>0:
                stop=new
                amends+=1
        if reason<0:
            continue
        k=j+1
        if not good[k]:
            return trades[:n],1
        price=bid[k] if side==1 else ask[k]
        gain=side*(price-paid)
        trades[n]=np.array([side,trigger,entered,j,k,paid,price,gain,gain-FEE,side*(mid[k]-mid[entered]),reason,amends])
        n+=1
        losses=losses+1 if gain<FEE else 0
        if not flip or reason!=1 or n>=4 or losses>=2 or j>=SPAN-3:
            break
        # At this touch, reversing the position and exiting use the same BBO side.
        side=-side
        entered=k
        trigger=j
        paid=price
        stop=lo-buffer*width if side==1 else hi+buffer*width
        amends=0
    return trades[:n],0


def run_day(day,date,features=()):
    times=day["t_ns"]
    if np.any(np.diff(times)<=0):
        raise ValueError("non-monotonic one-second inputs")
    anchors,outcomes,legs=[],[],[]
    day_start=pd.Timestamp(date,tz="UTC").value
    for origin in range(day_start,day_start+86400*SECOND,SPAN*SECOND):
        i=times.searchsorted(origin)
        present=i<len(times) and times[i]==origin
        eligible=bool(present and day["valid"][i] and day["quote_valid"][i] and
                      np.isfinite(day["B"][i]+day["C"][i]) and day["C"][i]>day["B"][i] and
                      day["B"][i]<=day["mid"][i]<=day["C"][i])
        key=dict(date=str(date),anchor_ns=origin+SECOND)
        if eligible:
            lo,hi=day["B"][i],day["C"][i]
            j=times.searchsorted(origin+SPAN*SECOND)
            offsets=((times[i:j]-origin)//SECOND).astype(int)
            good=np.zeros(SPAN,dtype=bool)
            good[offsets]=day["quote_valid"][i:j] & (day["epoch"][i:j]==day["epoch"][i])
            data=[]
            for field in ("bid","ask","mid"):
                a=np.full(SPAN,np.nan)
                a[offsets]=day[field][i:j]
                data.append(a)
            activity,transitions,escape,observed=structure(data[2],good,lo,hi)
            pair=str(day["b_id"][i])+"|"+str(day["c_id"][i])
        else:
            lo=hi=activity=np.nan
            transitions=escape=observed=0
            pair="UNKNOWN"
        anchor=dict(**key,row_idx=int(i) if present else -1,eligible=eligible,activity=activity,
                    lower=lo,upper=hi,pair=pair,traversals=transitions,break_side=escape,observed_seconds=observed)
        if features:
            anchor.update(dict(zip(features,day["x"][i] if eligible else np.full(len(features),np.nan))))
        anchors.append(anchor)
        for rule in RULES:
            tr=np.empty((0,len(FIELDS)))
            unknown=0
            if eligible and rule.name!="WAIT":
                tr,unknown=simulate(*data,good,lo,hi,rule.band,rule.confirmation,rule.exit_fraction,rule.stop_buffer,
                                    rule.hold_s,rule.flip,rule.lock)
            net=np.nan if unknown else tr[:,8].sum()
            gross=np.nan if unknown else tr[:,7].sum()
            outcomes.append(dict(**key,rule=rule.name,net=net,gross=gross,n=len(tr),unknown=unknown,
                                 known_closed_net=tr[:,8].sum(),net_mid_gross=tr[:,9].sum()))
            for k,values in enumerate(tr):
                leg=dict(zip(FIELDS,values))
                leg["reason"]=REASONS[int(leg["reason"])]
                for col in ("entry_signal","entry_fill","exit_signal","exit_fill","side","stop_updates"):
                    leg[col]=int(leg[col])
                legs.append(dict(**key,rule=rule.name,leg=k+1,**leg))
    return tuple(pd.DataFrame(rows) for rows in (anchors,outcomes,legs))


def run():
    from . import context
    path=Path("data/derived/feature_week_v2/final_parallel2/days")
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for d in sorted(path.iterdir()):
        if d.is_dir():
            records.append(run_day(context.load_day(d.name),d.name,context.FEATURES))
    for key,parts in zip(("anchors","outcomes","trades"),zip(*records)):
        result=pd.concat(parts,ignore_index=True)
        result.to_parquet(OUT/f"{key}.parquet",index=False)

if __name__=="__main__":
    run()
