"""Compare a fixed minute to quote-state recovery after the declared risk clock."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import LAT,NS
from .dataset import OUT
from .macro_compute import apply_guard,risk_window,trade_inputs
from .macro_schedule import TZ


def deadline(day,stamp,actual_fomc):
    end=pd.Timestamp(day+" 17:00",tz=TZ).value
    future=[t for t,_ in market_clocks(day) if t>stamp]
    if actual_fomc:future.append(stamp+30*60*NS)
    return min([end,*future])


def seconds(data,begin,count):
    raw,t,b,a,seg=data
    if count<1:return np.empty((0,2))
    marks=begin+np.arange(10*count+1,dtype=np.int64)*LAT
    ix=t.searchsorted(marks,"right")-1;j=raw.searchsorted(marks,"right")-1
    k=np.maximum(0,ix);jr=np.maximum(0,j)
    good=(ix>=0)&(j>=0)&(marks>=raw[0])&(marks<=raw[-1])&(marks-raw[jr]<=15*NS)&(seg[k]>=0)
    def windows(x):return np.lib.stride_tricks.sliding_window_view(x,11)[::10]
    bid=b[k]/10.;ask=a[k]/10.;mid=(bid+ask)/2
    valid=windows(good).all(1)&(seg[k][0:-1:10]==seg[k][10::10])
    return np.where(valid[:,None],np.column_stack([windows(ask-bid).max(1),np.ptp(windows(mid),axis=1)]),np.nan)


def reopen_clock(data,stamp,stop):
    history=seconds(data,stamp-600*NS,480)
    known=np.isfinite(history).all(1)
    levels=np.nanquantile(history,[.90],axis=0)[0] if known.sum()>=432 else np.full(2,np.nan)
    count=max(0,(stop-stamp)//NS)
    path=seconds(data,stamp,count)
    valid=np.isfinite(path).all(1)
    enough=path<=levels[None,:]+1e-8
    records={}
    for name,calm in [("spread5",enough[:,0]),("spread_range5",enough.all(1))]:
        stable=valid&calm
        hits=(np.flatnonzero(np.lib.stride_tricks.sliding_window_view(stable,5).all(1))+5
              if len(stable)>=5 else np.array([],int))
        elapsed=int(hits[0]) if len(hits) else count
        until=stamp+elapsed*NS if len(hits) else stop
        row=dict(ready=bool(len(hits)),resume_ns=until,seconds=(until-stamp)/NS,
                 prior_known=int(known.sum()),spread90=levels[0],range90=levels[1],
                 gap_before_decision=not valid[:elapsed].all() if elapsed else True)
        records[name]=row
    records["fixed60"]=dict(ready=stamp+60*NS<stop,resume_ns=min(stamp+60*NS,stop),
                           seconds=min(60,(stop-stamp)/NS),prior_known=int(known.sum()),spread90=levels[0],
                           range90=levels[1],gap_before_decision=not valid[:min(60,count)].all())
    for row in records.values():
        if row["ready"] and row["resume_ns"]+30*NS<=stop:
            after=risk_window(data,row["resume_ns"],30,True)
            # Inputs for adaptive recovery end at resume_ns. Outcomes project the following 30 seconds.
            row.update({"post_"+k:v for k,v in after.items()})
    return records


def run():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    inv=pd.read_csv(OUT/"macro_control_inventory.csv").query("active_schedule")
    origins=trade_inputs()
    panels=[];changed=[]
    for n,(day,g) in enumerate(inv.groupby("day"),1):
        data=tape(day)
        clocks={}
        for v in g.itertuples():
            t=int(v.time_ns);stop=deadline(day,t,v.schedule=="actual" and v.family=="FOMC")
            if stop<=t:continue
            measures=reopen_clock(data,t,stop)
            clocks[(v.schedule,t)]=measures
            for kind,row in measures.items():
                panels.append(dict(source_day=v.source_day,day=day,schedule=v.schedule,family=v.family,
                                   time_ns=t,normal_deadline=stop,rule=kind,**row))
        for sched,grp in g.groupby("schedule"):
            for source_set,z in [("all",grp),("exclude_discovery",grp[~grp.discovered])]:
                stamps=sorted(t for t in z.time_ns if (sched,t) in clocks)
                for rule in ["spread5","spread_range5"]:
                    resume={t:int(clocks[(sched,t)][rule]["resume_ns"]) for t in stamps}
                    for r in origins[origins.day.eq(day)].itertuples():
                        keep,cash,end,action=apply_guard(data,r,stamps,rule,resume)
                        if action!="untouched":changed.append(dict(id=r.id,day=day,system=r.system,rule=rule,
                            schedule=sched,set_name=source_set,keep=keep,payout=cash,finish=end,action=action))
        if n%20==0:print("reopen native dates",n,flush=True)
    pd.DataFrame(panels).to_parquet(OUT/"macro_reopen_windows.parquet",index=False)
    pd.DataFrame(changed).to_parquet(OUT/"macro_reopen_changes.parquet",index=False)


if __name__=="__main__":run()
