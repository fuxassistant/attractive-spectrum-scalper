"""Independent audit of the first profitable observable state and its inputs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .verify import (Checks, EXIT_REASONS, NS, ROOT, STATUS, Order, Stop, _admission,
                     _entry, _native, _sha, _sources, replay)
from spectrum.market.calendar import MarketCalendar


def first_observed_gate(tape,origin,order):
    t,bid,ask=tape
    status,reason,fill=_entry(t,bid,ask,origin,order,120*NS,100_000_000)
    if fill is None:
        return None
    i=int(t.searchsorted(fill,side="right")-1)
    until=int(t.searchsorted(fill+540*NS,side="left"))
    buy=order.side==1
    entry=float((ask if buy else bid)[i])
    mark=(bid if buy else ask)[i:until]
    gross=order.side*(mark-entry)
    terminated=np.flatnonzero((order.side*(mark-order.target)>=0)|(order.side*(mark-order.stop)<=0))
    stop=int(terminated[0]) if terminated.size else len(mark)
    events=np.flatnonzero(gross[:stop]-.30>=.25*order.risk)
    if not events.size:
        return None
    k=int(events[0])
    clock=fill if k==0 else int(t[i+k])
    return dict(gate_ns=clock,live_age=(clock-fill)/NS,entry_delay=(fill-origin)/NS,
                live_net_r=(gross[k]-.30)/order.risk,live_adverse_r=max(0.,-float(gross[:k+1].min()))/order.risk,
                target_left_r=order.side*(order.target-mark[k])/order.risk)


def _order_for(row):
    side=int(row.side)
    # Serialized level parameters are outcomes of origin geometry only.
    confirm=max(.10,round(np.rint(.12*row.width/.10)*.10,8))
    return Order(side,row.setup_px,confirm,row.target_px,row.stop_px,row.risk)


def _path_at(tape,clock,side,risk):
    t,b,a=tape
    anchor=np.array([clock-s*NS for s in range(31)],dtype=np.int64)
    indices=t.searchsorted(anchor,side="right")-1
    valid=(indices>=0)&(anchor-t[indices]<=5*NS)
    mid=np.where(valid,(b[indices]+a[indices])/2,np.nan)
    path={"path_"+str(s)+"s":(mid[0]-mid[s])*side/risk for s in (1,3,5,10,20,30)}
    return {**path, "path_abs_10s":np.sum(np.abs(np.diff(mid[:11])))/risk,
            "path_abs_30s":np.sum(np.abs(np.diff(mid)))/risk,
            "path_spread":(a[indices[0]]-b[indices[0]])/risk}


def _flow_at(source,clock,side,epoch):
    names=("imbalance_l1","trade_buy_5s","trade_sell_5s","trade_unknown_5s","add_bid_5s","add_ask_5s",
           "remove_bid_5s","remove_ask_5s","matched_fill_remove_bid_5s","matched_fill_remove_ask_5s",
           "depth_bid_4","depth_ask_4","trade_buy_30s","trade_sell_30s")
    cols=["available_ns","epoch","admissible"] + [c for name in names for c in (name,name+"__known")]
    rows=pq.read_table(source, columns=cols,filters=[("available_ns",">=",clock-2*NS),("available_ns","<=",clock)]).to_pandas()
    vals={k:np.nan for k in names}
    if len(rows):
        row=rows.loc[rows.available_ns.eq(rows.available_ns.max())].iloc[-1]
        if row.admissible and row.epoch==epoch:
            vals.update({k:float(row[k]) for k in names if row[k+"__known"]})
    def skew(left,right):
        a,b=vals[left],vals[right]
        return side*(a-b)/(a+b+1)
    trade=vals["trade_buy_5s"]+vals["trade_sell_5s"]
    unk=vals["trade_unknown_5s"]
    return {"flow_5":skew("trade_buy_5s","trade_sell_5s"), "flow_30":skew("trade_buy_30s","trade_sell_30s"),
            "flow_unknown":unk/(1+unk+trade), "flow_activity":np.log1p(trade),
            "book_imb":side*vals["imbalance_l1"], "book_depth":skew("depth_bid_4","depth_ask_4"),
            "book_size":np.log1p(vals["depth_bid_4"]+vals["depth_ask_4"]),
            "book_add":skew("add_bid_5s","add_ask_5s"), "book_remove":skew("remove_bid_5s","remove_ask_5s"),
            "book_matched":skew("matched_fill_remove_bid_5s","matched_fill_remove_ask_5s")}


def verify(root, scope="pilot", freeze=None, samples_per_class=3):
    root=Path(root)
    p=json.loads((root/"protocol.json").read_text())
    cfg=p["config"]
    sources=_sources({"start_date":"2025-10-01","end_exclusive":"2026-05-01"})
    dates=sorted(p["dates"])
    if max(dates)>="2026-05-01":
        raise ValueError("Unexpected date past development boundary")
    check=Checks()
    check("all_source_dates",dates==sorted(sources))
    if scope!="all":
        dates=[d for d in dates if d<cfg["training_end_exclusive"]]
        if scope=="pilot":
            dates=dates[:3]
    elif freeze is None or not Path(freeze).is_file():
        raise ValueError("Supply frozen profit-policy receipt before full verification")
    complete = json.loads((root/"complete.json").read_text()) if (root/"complete.json").exists() else {}
    random=np.random.default_rng(71911)
    sample={}
    gates=Counter()
    key_cols=["origin_ns","side","scale_s","target_frac"]
    gate_cols=["live_age","entry_delay","live_net_r","live_adverse_r","target_left_r","flow_5","path_1s"]
    for dt in dates:
        path=root/"days"/(dt+".parquet")
        if complete:
            check("checkpoint",_sha(path)==complete[dt])
        rows=pd.read_parquet(path)
        if rows.empty:
            continue
        check("unique_arms",not rows.duplicated(key_cols).any())
        check("same_source_date",rows.date.eq(dt))
        active=rows.gate_ns.ge(0)
        check("entry_before_gate",rows.loc[active,"gate_ns"] >= (rows.origin_ns+rows.fill_offset)[active])
        check("gate_before_timeout", rows.loc[active,"gate_ns"] < (rows.origin_ns+rows.fill_offset+540*NS)[active])
        check("no_branch_before_gate",rows.loc[~active,[k for k in gate_cols if k in rows]].isna().all(axis=1))
        gates["reached"]+=int(active.sum())
        gates["no_gate_and_censored"]+=int((~active & rows.status.eq(2)).sum())
        gates["censored_after_gate"]+=int((active & rows.status.eq(2)).sum())
        check("initial_risk",np.isclose(rows.risk,np.maximum(.50,.25*rows.width),rtol=0,atol=1e-7))
        rows["prng"]=random.random(len(rows))
        rows["gated"]=active
        grouping= ["side","scale_s","status","gated"]
        for key, group in rows.groupby(grouping):
            sub=group.nsmallest(samples_per_class,"prng")
            if key in sample:
                sub=pd.concat([sample[key],sub]).nsmallest(samples_per_class,"prng")
            sample[key]=sub
    chosen=pd.concat(sample.values()).drop_duplicates(["date"]+key_cols)
    calendar=MarketCalendar()
    for dt,day in chosen.groupby("date"):
        src=sources[dt]
        features=ROOT/src["features"]/"features.parquet"
        for row in day.itertuples(index=False):
            order=_order_for(row)
            clock=int(row.origin_ns)
            raw=_native(ROOT/src["market"]/"quotes.parquet",clock,calendar,int(row.scale_s),666)
            if raw is None:
                raise ValueError(f"Missing native prefix {dt}/{clock}")
            t,b,a,epoch=raw
            check("native_origin_admitted",_admission(features,clock,epoch))
            # Both absolute anchor levels come from the older segment, and they
            # predate every price on which the existence/quality of a gate depends.
            times=clock+NS*np.arange(-row.scale_s,-row.scale_s//2,dtype=np.int64)
            idx=t.searchsorted(times,side="right")-1
            m=(a[idx]+b[idx])*.5
            edge=m.min() if order.side==1 else m.max()
            width=m.max()-m.min()
            def tick(x):
                return round(np.rint(x/.10)*.1,8)
            stop=tick(edge-order.side*.10*width)
            stop=min(stop,tick(edge)-.1) if order.side==1 else max(stop,tick(edge)+.1)
            check("native_levels",np.isclose(
                [width,tick(edge+order.side*.15*width),tick(edge+order.side*row.target_frac*width),stop],
                [row.width,row.setup_px,row.target_px,row.stop_px],rtol=0,atol=1e-7))
            known=first_observed_gate(raw[:3],clock,order)
            check("native_gate",row.gate_ns==(-1 if known is None else known["gate_ns"]))
            base=Stop(0,0,-1,0,np.nan,0)
            hard=replay(raw[:3],clock,order,base)
            check("native_status",STATUS[int(row.status)]==hard["status"])
            if "net" in hard:
                check("native_hard_net",np.isclose(row.net_hard,hard["net"],rtol=0,atol=1e-7))
            if known is None:
                continue
            gate=known["gate_ns"]
            trunc=t.searchsorted(gate,side="right")
            prefix=tuple(arr[:trunc] for arr in raw[:3])
            gate_only=first_observed_gate(prefix,clock,order)
            check("gate_prefix_invariance",gate_only==known)
            calculated={**known,**_path_at(prefix,gate,order.side,order.risk),**_flow_at(features,gate,order.side,epoch)}
            for k,value in calculated.items():
                ok = getattr(row,k)==value if k=="gate_ns" else np.isclose(getattr(row,k),value,rtol=0,atol=1e-7,equal_nan=True)
                check("native_"+k,ok,dict(date=dt,origin=clock,side=order.side,field=k))
            for name,arm,dist,floor,age in cfg["treatments"]:
                stop_rule=Stop(0.,0.,arm,dist,np.nan if floor is None else floor,age)
                result=replay(raw[:3],clock,order,stop_rule)
                active_at=result.get("activation_offset_ns",-1)
                check("treatments_equal_before_gate",active_at==-1 or clock+active_at>=gate)
                check("outcome_censor_known",np.isfinite(getattr(row,"net_"+name))==(result["status"]=="COMPLETE"))
                if result["status"]=="COMPLETE":
                    for saved, expected in [("net","net"),("mae","mae"),("dd","giveback"),("hold","hold_s")]:
                        check("native_treatment_"+saved,np.isclose(getattr(row,saved+"_"+name),result[expected],rtol=0,atol=1e-7))
                    check("native_treatment_reason",EXIT_REASONS[int(getattr(row,"reason_"+name))]==result["reason"])
    return {**check.record(),"scope":scope,"days":len(dates),"native_cases":len(chosen),"gate_population":dict(gates)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--scope",choices=["pilot","train","all"],default="pilot")
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    report=verify(args.root,args.scope,freeze=args.freeze)
    text=json.dumps(report,indent=2,ensure_ascii=False)
    if args.write:
        (args.root/("native_audit_"+args.scope+".json")).write_text(text,encoding="utf-8")
    print(text)
    raise SystemExit(report["status"]!="PASS")
