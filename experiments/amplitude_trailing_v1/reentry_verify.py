"""Audit common second-entry states, signal timing and quote execution on both cost assumptions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .profit_verify import _path_at, _flow_at
from .verify import Checks, NS, ROOT, Order, Stop, _admission, _native, _sources, _sha, replay
from spectrum.market.calendar import MarketCalendar


def _contract(row,side,confirm,hold):
    edge = row.lower if side==1 else row.upper
    width = row.upper-row.lower
    def tick(v):
        return round(np.rint(v/.1)*.1,8)
    entry=tick(edge+side*.15*width)
    target=tick(edge+side*.5*width)
    stop=tick(edge-side*.10*width)
    bound=tick(edge)-side*.1
    stop=round(min(stop,bound) if side==1 else max(stop,bound),8)
    distance=max(.1,tick(.12*width)) if confirm else 0.
    return Order(side,entry,distance,target,stop,max(.50,.25*width),hold)


def _check_trade(check,result,row,prefix,arm):
    def get(col):
        return getattr(row,prefix+col)
    check("native_"+prefix+"status",get("status")==result["status"])
    if result["status"]=="UNKNOWN":
        check("native_"+prefix+"censor",np.isnan(get("net")))
    elif result["status"] in ("NO_ENTRY","MISSED"):
        check("native_"+prefix+"flat_money",get("net")==0)
    if result["status"]!="UNKNOWN":
        check("native_"+prefix+"reason",get("reason")==result["reason"])
    for name, field in (("entry_ns","entry_offset_ns"),("exit_ns","exit_offset_ns")):
        expected=arm+result[field] if field in result else -1
        check("native_"+prefix+name,get(name)==expected)
    for k in ("entry_price","exit_price","net","mae","mfe","giveback","hold_s"):
        if k in result:
            check("native_"+prefix+k,np.isclose(get(k),result[k],atol=1e-7,rtol=0))


def verify(root,scope,freeze):
    root=Path(root)
    meta=json.loads((root/"protocol.json").read_text())
    cfg=meta["config"]
    if cfg["end_exclusive"]>"2026-05-01":
        raise ValueError("Refuse dates after development")
    check=Checks()
    sources=_sources(cfg)
    days=[d for d in meta["dates"] if scope=="all" or d<"2026-02-01"]
    if scope=="pilot":
        days=days[:3]
    if scope=="all" and (freeze is None or not Path(freeze).is_file()):
        raise ValueError("Await frozen second-entry selection")
    sample={}
    random=np.random.default_rng(91383)
    counts={"gates":0,"unarmed":0,"game_slots":0}
    for day in days:
        path=root/"days"/day
        receipt=json.loads((path/"receipt.json").read_text())
        for filename,digest in receipt["tables"].items():
            check("checkpoint_digests",_sha(path/filename)==digest)
        st=pd.read_parquet(path/"states.parquet")
        check("unique_common_games",st.origin_ns.is_unique)
        ready=st.gate_reason.eq("READY")
        counts["gates"]+=int(ready.sum())
        counts["unarmed"]+=int(st.first_status.eq("NOT_ARMED").sum())
        counts["game_slots"]+=len(st)
        expected=[]
        for i in range(len(st)):
            ranked=sorted((hashlib.sha256(f"reentry:{day}:{i//3}:{d}".encode()).digest(),d) for d in [180,360,540])
            expected.append(ranked[i%3][1])
        check("exogenous_duration",st.game_s==expected)
        check("common_gate_after_close",st.loc[ready,"gate_ns"].eq(st.loc[ready,"first_exit_ns"]+NS))
        if not ready.any():
            check("no_gate_no_choices",not (path/"choices.parquet").exists())
            continue
        c=pd.read_parquet(path/"choices.parquet")
        check("five_common_actions",len(c)==int(ready.sum())*5 and not c.duplicated(["origin_ns","action"]).any())
        check("every_ready_has_choices",set(c.origin_ns.unique())==set(st.loc[ready,"origin_ns"]))
        check("paid_absolute_rearm_clock",c.gate_ns==c.origin_ns.map(st.set_index("origin_ns").gate_ns))
        check("cancel_zero", c.loc[c.action.eq("CANCEL"),["net","stress_net"]].eq(0))
        check("signal_has_asof_book",st.loc[ready,"gate_quote_ns"]<=st.loc[ready,"gate_ns"])
        check("signal_has_asof_features",st.loc[ready,"flow_publication_ns"]<=st.loc[ready,"gate_ns"])
        joined = c.merge(st,on=["date","origin_ns","gate_ns"],validate="many_to_one")
        joined["random"]=random.random(len(joined))
        for cols in (["action","reason","status"],["action","stress_reason","stress_status"],["first_reason","game_s","first_side"]):
            for group,sub in joined.groupby(cols,sort=False):
                key=(tuple(cols),group)
                rows=sub.nsmallest(2,"random")
                sample[key]=(pd.concat([rows,sample[key]]).nsmallest(2,"random") if key in sample else rows)
    chosen=pd.concat(sample.values()).drop_duplicates(["date","origin_ns","action"])
    calendar=MarketCalendar()
    for (date,origin),group in chosen.groupby(["date","origin_ns"]):
        ctx=group.iloc[0]
        src=sources[date]
        feature_file=ROOT/src["features"]/"features.parquet"
        raw=_native(ROOT/src["market"]/"quotes.parquet",origin,calendar,360,546)
        if raw is None:
            raise ValueError(f"Missing native arm {origin}")
        t,b,a,epoch=raw
        clock=int(origin)
        end=clock+int(ctx.game_s)*NS
        # Compute original position directly from native last quote, independently of sequential outcomes.
        oi=t.searchsorted(clock,side="right")-1
        mid0=(a[oi]+b[oi])*.5
        side=1 if (mid0-ctx.lower)/(ctx.upper-ctx.lower)<=.5 else -1
        check("first_side",side==ctx.first_side)
        plan=_contract(ctx,side,True,min(120,ctx.game_s*.5))
        stop=Stop(0.,0.,-1.,0.,np.nan,0.)
        first=replay(raw[:3],clock,plan,stop,ttl_s=90,end_ns=end)
        _check_trade(check,first,ctx,"first_",clock)
        gate=origin+first["exit_offset_ns"]+NS
        check("native_gate",gate==ctx.gate_ns)
        gi=t.searchsorted(gate,side="right")-1
        check("native_gate_quote",ctx.gate_quote_ns==t[gi])
        check("native_gate_admission",_admission(feature_file,gate,epoch))
        check("native_state_width",np.isclose((.5*(a[gi]+b[gi])-ctx.lower)/(ctx.upper-ctx.lower),
                                               ctx.gate_pos,atol=1e-8,rtol=0))
        inputs={**_flow_at(feature_file,gate,side,epoch),**_path_at(raw[:3],gate,side,plan.risk)}
        for name,value in inputs.items():
            check("asof_"+name,np.isclose(value,ctx[name],rtol=0,atol=1e-7,equal_nan=True))
        for row in group.itertuples(index=False):
            if row.action=="CANCEL":
                continue
            sd=side if row.action.startswith("SAME") else -side
            p=_contract(ctx,sd,row.action.endswith("RECLAIM"),int(ctx.game_s))
            for prefix,fee,delay in (("",.3,100_000_000),("stress_",.5,200_000_000)):
                result=replay(raw[:3],int(gate),p,stop,fee=fee,latency_ns=delay,ttl_s=120,end_ns=end)
                _check_trade(check,result,row,prefix,gate)
    return {**check.record(),"scope":scope,"days":len(days),"native_action_rows":len(chosen),"population":counts}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scope",choices=["pilot","train","all"],default="pilot")
    p.add_argument("--freeze",type=Path)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    result=verify(args.root,args.scope,args.freeze)
    text=json.dumps(result,indent=2)
    if args.write:
        (args.root/("native_audit_"+args.scope+".json")).write_text(text,encoding="utf8")
    print(text)
    raise SystemExit(result["status"]!="PASS")
