"""Independent one-price state machine for source contributions to stop memory."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.amplitude_oracle_v1 import episodes
from .build import write_json,sha256
from .stop_memory import ADDR,FIELD,WIDTH,NS,gates


@njit(cache=True)
def scalar(t,bid,ask,segment,lo,hi,gate,bin_no):
    out=np.zeros(11,np.float64)
    active=False;incoming=0;previous_mid=0;last_seen=-1
    age=5*NS;last_quote=0;last_segment=-1;covered=0.
    floor=bin_no*WIDTH
    for j in range(len(t)):
        this=t[j]
        if this>hi:break
        valid=segment[j]>=0
        if j>0 and last_segment>=0 and this-last_quote>age and active:
            # Age equals limit is still supported; first following nanosecond is unknown.
            when=last_quote+age+1
            if lo<when<=hi:out[10]+=1.
            active=False
        connected=j>0 and valid and last_segment>=0 and last_segment==segment[j] and this-last_quote<=age
        if not connected and active:
            if this>lo:out[10]+=1.
            active=False
        if valid:
            mid=(bid[j]+ask[j])//2
            inside=floor<=mid<floor+WIDTH
            if connected and this>lo:
                small=min(mid//WIDTH,previous_mid//WIDTH)
                large=max(mid//WIDTH,previous_mid//WIDTH)
                if small<bin_no<large:out[9]+=1.
            if connected and active and (mid>=floor+WIDTH+100_000_000 or mid<floor-100_000_000):
                up=mid>=floor+WIDTH+100_000_000
                if this>lo and incoming!=0:
                    outcome=(5 if up else 8) if incoming>0 else (7 if up else 6)
                    out[outcome]+=1.
                active=False
            if inside and not active:
                active=True
                if this>lo:out[3 if connected else 4]+=1.
                incoming=0
                if connected:incoming=1 if previous_mid<floor else -1 if previous_mid>=floor+WIDTH else 0
            nxt=t[j+1] if j+1<len(t) else hi
            until=min(nxt,this+age,hi)
            seconds=max(0,until-max(this,lo))/NS
            covered+=seconds
            if inside:
                out[0]+=seconds;last_seen=until
            if floor<=bid[j]<floor+WIDTH:out[1]+=seconds
            if floor<=ask[j]<floor+WIDTH:out[2]+=seconds
            previous_mid=mid
        last_quote=this;last_segment=segment[j]
    if active and last_segment>=0 and lo<last_quote+age+1<=hi:out[10]+=1.
    age_s=(gate-last_seen)/NS if last_seen>lo or (last_seen>=0 and out[0]>0) else np.nan
    return covered,out,age_s


def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);p.add_argument("--memory",type=Path,required=True)
    a=p.parse_args();cfg=json.loads((a.memory/"protocol.json").read_text())["cfg"]
    catalog=episodes._development_catalog()
    original=gates(a.study)
    population=pd.read_parquet(a.memory/"states.parquet",columns=["entry_id","delay_s","stable_support"])
    pop=original.merge(population,on=["entry_id","delay_s"],validate="1:1")
    # Deterministic coverage of both sides, decision clocks, support classes and calendar months.
    pop["month"]=pop.date.str[:7]
    sample=pop.groupby(["month","delay_s","side","stable_support"],group_keys=False).sample(n=1,random_state=608)
    jobs={}
    days={d:pd.Timestamp(d,tz="UTC").value for d in catalog}
    for row in sample.itertuples():
        stop=int(round(row.stop_level*NS))//WIDTH
        for win,(first,last) in cfg["windows"].items():
            begin=row.gate_ns-first*NS;end=row.gate_ns-last*NS
            for day,n in days.items():
                if (n>=end or n+86400*NS<=begin or
                    catalog[day]["entry"]["selection"]["symbol"]!=catalog[row.date]["entry"]["selection"]["symbol"]):continue
                jobs.setdefault(day,[]).append((row.gate_id,win,max(begin,n),min(end,n+86400*NS),
                                               row.gate_ns,(stop,stop+2*row.side,stop-2*row.side)))
    checks=0;norm_max=0.;evidence=[]
    for day,reqs in sorted(jobs.items()):
        source=episodes.load_native(day)
        # Keep rightmost simultaneous update; this independent reduction preserves source order.
        index=np.flatnonzero(np.r_[source.t_ns[1:]!=source.t_ns[:-1],True])
        t=source.t_ns[index];bi=np.rint(source.bid[index]*NS).astype(np.int64)
        of=np.rint(source.ask[index]*NS).astype(np.int64);seg=source.segment[index]
        checkpoints=pd.read_parquet(a.memory/"by_source"/(day+".parquet")).set_index(["gate_id","window"])
        for i,w,begin,end,gate,places in reqs:
            actual=checkpoints.loc[(i,w)]
            for addr,bin_no in zip(ADDR,places):
                covered,values,age=scalar(t,bi,of,seg,begin,end,gate,bin_no)
                expected=np.r_[covered,values,age]
                got=actual[["covered_s",*[addr+"_"+k for k in FIELD],addr+"_age_s"]].to_numpy(float)
                if not np.allclose(expected,got,rtol=2e-10,atol=2e-7,equal_nan=True):
                    raise AssertionError((day,i,w,addr,expected,got))
                norm_max=max(norm_max,float(np.nanmax(abs(expected-got))))
                checks+=len(got)
        evidence.append(dict(date=day,native_sha256=source.source_sha256,contributions=len(reqs)))
    write_json(a.memory/"native_verification.json",dict(status="PASS",sampled_gates=len(sample),
            source_days=evidence,comparison_count=checks,max_abs_err=norm_max,
            tested=["available_ns grouped by final publication","one-bin dwell/age/jump/mature fate machine",
                    "both temporal scales and three distinct absolute coordinates"],code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
