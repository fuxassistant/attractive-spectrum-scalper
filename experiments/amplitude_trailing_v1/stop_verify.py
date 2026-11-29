"""Independent prefix and execution checks for negative-gate branch tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.amplitude_oracle_v1.episodes import NS
from .build import sha256,write_json


def require(check,msg):
    if not check:raise AssertionError(msg)


def sample_dates(xs):
    d=np.sort(xs.date.unique())
    return d[np.linspace(0,len(d)-1,12).astype(int)]


def bits(data,start_ns,end_ns):
    p=Path(data["source"])
    # Recover the ordered native source interval, including an anchor before the
    # fill. Source ordinals disambiguate messages that share publication time.
    q=pq.read_table(p,columns=["available_ns","bid_nano","ask_nano","epoch","valid"],
        filters=[("available_ns",">=",start_ns-6*NS),("available_ns","<=",end_ns+6*NS)]).to_pandas()
    return q


def segment_at(q,arrival,decision):
    ts=q.available_ns.to_numpy()
    anchor=np.searchsorted(ts,arrival,"right")-1
    require(anchor>=0,"No source anchor")
    # A single fixed-entry position must start in the original epoch.
    t0=q.iloc[anchor]
    good=(q.valid & (q.epoch==t0.epoch)&(q.bid_nano>0)&(q.ask_nano>q.bid_nano)).to_numpy()
    require(good[anchor],"Entry publication invalid")
    end=anchor+1
    while end<len(q) and good[end] and ts[end]-ts[end-1]<=5*NS:end+=1
    groups=q.iloc[anchor:end].drop_duplicates("available_ns",keep="last")
    return groups.available_ns.to_numpy(),groups.bid_nano.to_numpy()/NS,groups.ask_nano.to_numpy()/NS


def audit_one(r,e,dayrec,delays):
    arr=r.entry_ns;end=arr+540*NS
    q=bits(dayrec,arr,min(r.breach_ns+8*NS,end))
    t,b,a=segment_at(q,arr,r.decision_ns)
    p=b if e.side==1 else a
    valid=(t<end)
    event=np.maximum(t[valid],arr)
    stopmask=e.side*(p[valid]-e.stop_level)<=0
    targetmask=e.side*(p[valid]-e.target_level)>=0
    where=np.flatnonzero(stopmask|targetmask)
    require(len(where)>0 and stopmask[where[0]],"A different first event")
    require(event[where[0]]==r.breach_ns,"Independent first stop clock differs")
    require(abs(p[where[0]]-r.breach_px)<1e-8,"Independent first stop quote differs")
    for d in delays.itertuples(index=False):
        horizon=r.breach_ns+d.delay_s*NS
        new=t[(t>r.breach_ns)&(t<=horizon)]
        # Every possible timer deadline follows either the initial breach or a
        # future quote that could start a fresh breach. Evaluate all such clocks.
        clocks=np.unique(np.r_[r.breach_ns,new,new+8*NS,r.breach_ns+8*NS,horizon,end])
        clocks=clocks[(clocks>=r.breach_ns)&(clocks<=horizon)]
        first=None;active=1
        for now in clocks:
            if now>t[-1]:active=-1;break
            ix=np.searchsorted(t,now,"right")-1
            if now>=end or e.side*(p[ix]-e.target_level)>=0:active=0;break
            adverse=e.side*(e.stop_level-p[ix])
            if adverse<0:first=None
            else:
                if first is None:first=now
                if adverse>=.5-1e-10 or now-first>=8*NS:active=0;break
        require(active==d.active,"Delayed support/pending action mismatch")
        if active==1:
            require(d.observation_ns==horizon and d.flow_available_ns<=horizon,"Delayed lookahead")
            for delay in (100,250):
                clk=min(horizon+delay*1_000_000,end)
                expected=(e.side*(p[np.searchsorted(t,clk,"right")-1]-e.entry_price)-.30
                          if clk<=t[-1] else np.nan)
                require(np.isclose(expected,getattr(d,f"close_{delay}"),atol=1e-8,rtol=0,equal_nan=True),
                        "Delayed close from wrong source price")


def verify(study):
    s=study/"stop_v1";dl=study/"stop_delay_v1"
    src=json.loads((study/"receipt.json").read_text())
    by_date={r["date"]:r for r in src["days"]}
    x=pd.read_parquet(s/"states.parquet")
    admission=pd.read_parquet(s/"admission.parquet")
    y=pd.read_parquet(s/"payoffs.parquet")
    dx=pd.read_parquet(dl/"states.parquet")
    dy=pd.read_parquet(dl/"payoffs.parquet")
    e=pd.read_parquet(study/"entries.parquet").set_index("entry_id")
    require(set(e[e.entry_status==1].index)==set(admission.entry_id) and not admission.entry_id.duplicated().any(),
            "Populations differ")
    req=set(x.entry_id)
    require(req==set(admission.loc[admission.kind=="BREACH","entry_id"]) and not x.entry_id.duplicated().any(),
            "Final eligibility depends on outcome")
    require(len(y)==len(req)*32 and not y.duplicated(["entry_id","target_fraction","guard","latency_ms"]).any(),
            "Missing counterfactuals")
    require((x.flow_available_ns<=x.breach_ns).all(),"Flow from future at breach")
    require(dx.observation_ns.dtype=="int64" and (dx.flow_available_ns<=dx.observation_ns).all(),"Future book or lossy clock")
    require(len(dx)==len(req)*3 and len(dy)==len(dx),"Missing clocks")
    active=dx.pivot(index="entry_id",columns="delay_s",values="active")
    require(not (((active[1]!=1)&(active[3]==1))|((active[3]!=1)&(active[5]==1))).any(),"Reopened a submitted order")
    for lat,g in y[y.guard=="hard"].groupby("latency_ms"):
        for col in ("net","hold_s","status","reason"):
            a=g.pivot(index="entry_id",columns="target_fraction",values=col)
            require(np.allclose(a[.5],a[.85],equal_nan=True,rtol=0,atol=1e-8),"Target cap changed path before first stop")
    instant=x.loc[x.penetration_R*x.risk_unit>=.5-1e-10,"entry_id"]
    yy=y[(y.entry_id.isin(instant))&(y.latency_ms==100)&(y.target_fraction==.5)].pivot(
        index="entry_id",columns="guard",values="net")
    require(np.allclose(yy.hard,yy.primary,equal_nan=True,rtol=0,atol=1e-8),"Emergency stop failed at initial penetration")
    delays=dx.merge(dy,on=["entry_id","date","delay_s"],validate="1:1")
    require(delays.loc[delays.active!=1,["close_100","close_250"]].isna().all().all(),"Discretion after trigger")
    samples=[]
    for day in sample_dates(x):
        d=x[x.date==day].sort_values("entry_id")
        for position in np.linspace(0,len(d)-1,3).astype(int):samples.append(d.iloc[position])
    for r in samples:
        audit_one(r,e.loc[r.entry_id],by_date[r.date],delays[delays.entry_id==r.entry_id])
    out=dict(status="VERIFIED",native_sampled_branches=len(samples),native_sampled_clocks=3*len(samples),
             native_dates=len(set(r.date for r in samples)),all_initial_fills=len(admission),all_breaches=len(x),
             all_latency_cap_guard_rows=len(y),all_delayed_clocks=len(dx),initial_immediate_emergency=len(instant),
             code_sha256=sha256(Path(__file__)),stop_receipt_sha256=sha256(s/"receipt.json"),
             delay_receipt_sha256=sha256(dl/"receipt.json"))
    write_json(dl/"native_verification.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);verify(p.parse_args().study)
