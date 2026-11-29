"""Independent scalar audit of native address features using source packet boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes
from spectrum.market.queue import capture_tapes
from .build import sha256,write_json

NS=1_000_000_000
TICK=100_000_000


def values(tp,group_end,group_time,clock,tick,w,lag,side,native):
    # Binary search packet publication, then independently map to ordinal spans.
    lo_t,hi_t=clock-w*NS,clock-lag*NS
    i=np.searchsorted(group_time,lo_t,"right");j=np.searchsorted(group_time,hi_t,"right")
    a=0 if i==0 else group_end[i-1]+1
    b=0 if j==0 else group_end[j-1]+1
    inside=(np.abs(tp["price"][a:b].astype(float)-tick*TICK)<=TICK)&((tp["flags"][a:b]&32)==0)
    size=tp["size"][a:b][inside].astype(float)
    A,S=tp["action"][a:b][inside],tp["side"][a:b][inside]
    def qty(code,sidecode):return size[(A==ord(code))&(S==ord(sidecode))].sum()
    trades=A==ord("T");gross=size[trades].sum()
    buy,sell=qty("T","B"),qty("T","A");unknown=gross-buy-sell
    defend,other=("B","A") if side==1 else ("A","B")
    add,rem,filled=[qty(action,defend) for action in "ACF"]
    a2,c2,f2=[qty(action,other) for action in "ACF"]
    t=native.t_ns;i=np.searchsorted(t,lo_t,"right")-1;j=np.searchsorted(t,hi_t,"right")-1
    g=np.searchsorted(t,clock,"right")-1
    if i<0 or native.segment[i]!=native.segment[g] or native.segment[g]<0:
        return {c:np.nan for c in ["dwell","trade_log","trade_imb","trade_unknown","defense_A","defense_C",
                                   "defense_F","relative_AC","relative_F","M_count"]}
    prices=(native.bid[i:j+1]+native.ask[i:j+1])/2
    edges=np.r_[lo_t,t[i+1:j+1],hi_t]
    dwell=np.diff(edges)[np.abs(prices-tick/10)<=.1000001].sum()/(hi_t-lo_t)
    return dict(dwell=dwell,trade_log=np.log1p(gross),trade_imb=side*(buy-sell)/(1+gross),
                trade_unknown=unknown/(1+gross),defense_A=np.log1p(add),defense_C=np.log1p(rem),
                defense_F=np.log1p(filled),relative_AC=(add-rem-a2+c2)/(1+add+rem+a2+c2),
                relative_F=(filled-f2)/(1+filled+f2),M_count=np.log1p((A==77).sum()))


def run(raw):
    rec=json.loads((raw/"receipt.json").read_text());drec={r["date"]:r for r in rec["days"]}
    dates=sorted(drec);cat=episodes._development_catalog()
    members={m["key"]:m for m in json.loads((episodes.CATALOG/"run_config.json").read_text())["members"]}
    samples=[];scalars=0;checked=0;max_diff=0.
    for first in ("2025-10","2026-02","2026-03","2026-04"):
        date=next(d for d in dates if d.startswith(first));r=cat[date];m=members[r["entry"]["member_key"]]
        selected=dict(key=r["key"],**{k:r["entry"][k] for k in ("first_ordinal","last_ordinal","route","records")})
        _,tp=next(capture_tapes(m["archive"],m["member"],[selected],block_records=262144))
        n=episodes.load_native(date);last=np.flatnonzero(tp["flags"]&128);gt=tp["ts"][last]
        if not np.array_equal(gt,n.t_ns):raise ValueError("Publication grouping does not match native BBO")
        data=pd.read_parquet(raw/"days"/(date+".parquet"))
        for delay in (0,1,3,5):
            g=data[data.delay_s==delay].sort_values("entry_id")
            for ii in np.unique(np.linspace(0,len(g)-1,3).astype(int)):
                row=g.iloc[ii];clock=int(row.gate_ns);ix=np.searchsorted(n.t_ns,clock,"right")-1
                mid=(n.bid[ix]+n.ask[ix])/2;t=int(np.rint(row.stop_level*10));side=int(row.side)
                addresses=dict(stop=t,pre_stop=t,inner=t+4*side,outer=t-4*side,mirror=int(np.rint(20*mid-t)))
                for key,tick in addresses.items():
                    for win,w,off in (("5s",5,0),("20s",20,0),("prior",60,40)):
                        want=values(tp,last,gt,clock-int(key=="pre_stop"),tick,w,off,side,n)
                        for label,y in want.items():
                            v=row[f"{key}_{win}_{label}"]
                            if not np.isclose(v,y,rtol=0,atol=1e-8,equal_nan=True):
                                raise ValueError(f"{date} {row.entry_id} {delay} {key} {win} {label}: {v} != {y}")
                            if np.isfinite(v):max_diff=max(max_diff,float(abs(v-y)))
                            scalars+=1
                samples.append(dict(date=date,entry_id=int(row.entry_id),delay_s=delay))
        checked+=len(tp["ts"])
    for d,r in drec.items():
        p=raw/"days"/(d+".parquet")
        if sha256(p)!=r["file_sha256"]:raise ValueError("Day checksum "+d)
    result=dict(status="VERIFIED",sampled_gates=samples,raw_records_loaded=checked,
                field_checks=scalars,maximum_error=max_diff,days_hashed=len(dates),code_sha256=sha256(Path(__file__)))
    write_json(raw/"native_verification.json",result)
    print("VERIFIED",len(samples),"clocks",scalars,"fields",max_diff)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raw",required=True,type=Path);run(p.parse_args().raw)
