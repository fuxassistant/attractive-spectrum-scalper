"""First-stop decision states and matched counterfactual labels on native support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .build import HERE, snap, write_json
from . import kernel

NS = 1_000_000_000
DEPTH = ["depth_bid_4","depth_ask_4"]
COUNTERS = ["c_trade_buy","c_trade_sell","c_trade_unknown","c_add_bid","c_add_ask",
            "c_remove_bid","c_remove_ask","c_matched_fill_remove_bid","c_matched_fill_remove_ask",
            "c_post_trade_add_bid","c_post_trade_add_ask"]


def canonical(origin_id):
    b=hashlib.sha256(f"first-stop-v1/{origin_id}".encode()).digest()
    return int.from_bytes(b[:8],"little")%4


def first_stop(ts,bid,ask,arrival,deadline,side,stop,target):
    """Returns first event and current publication index. Same-timestamp final book only."""
    anchor=np.searchsorted(ts,arrival,"right")-1
    if anchor<0 or ts[-1]<arrival:
        raise ValueError("Fill outside support")
    last=np.searchsorted(ts,deadline,"left")
    # At fill the current book is known even if the actual fill falls between two publications.
    ix=np.arange(anchor,last)
    if len(ix)>1:
        ix=ix[np.r_[ts[ix[:-1]]!=ts[ix[1:]],True]]
    signed=side*(bid[ix] if side==1 else ask[ix])
    hit=(signed>=side*target)|(signed<=side*stop)
    if hit.any():
        n=int(np.argmax(hit)); i=int(ix[n])
        return ("TARGET" if signed[n]>=side*target else "BREACH"),max(arrival,int(ts[i])),i,ix[:n+1]
    return ("TIMEOUT" if ts[-1]>=deadline else "UNKNOWN"),None,None,None


def second_book(path,age):
    cols=["t_ns","available_ns","age_ns","epoch","book_valid","valid",*DEPTH,*COUNTERS]
    s=pq.read_table(path,columns=cols).to_pandas()
    # On a delayed packet use the last completely published chronological prefix.
    pub=np.maximum.accumulate(s.available_ns.to_numpy())
    good=s.valid.to_numpy()&s.book_valid.to_numpy()&(s.epoch.to_numpy()>=0)&(s.age_ns.to_numpy()<=age*NS)
    good&=(s.available_ns.to_numpy()-s.t_ns.to_numpy()<=age*NS)
    new=np.r_[True,(np.diff(s.t_ns.to_numpy())!=NS)|(np.diff(s.epoch.to_numpy())!=0)|~good[:-1]]
    segments=np.where(good,np.cumsum(new),-1)
    return s,pub,segments


def flow_features(s,pub,segments,now,ep,side,cfg):
    i=np.searchsorted(pub,now,"right")-1
    age=cfg["late_seconds_age_s"]*NS
    ok=(i>=0 and segments[i]>=0 and s.epoch.iat[i]==ep and now-s.t_ns.iat[i]<=age)
    result={"flow_available_ns":int(pub[i]) if ok else -1,"book_known":int(ok)}
    bid=s.depth_bid_4.iat[i] if ok else np.nan
    ask=s.depth_ask_4.iat[i] if ok else np.nan
    result["book_pressure4"]=side*(bid-ask)/(bid+ask) if bid+ask>0 else np.nan
    result["book_log_depth4"]=np.log1p(bid+ask)
    defense="bid" if side==1 else "ask"
    for w in cfg["flow_windows_s"]:
        at=now-w*NS;j=np.searchsorted(pub,at,"right")-1
        known=ok and j>=0 and segments[j]==segments[i] and at-s.t_ns.iat[j]<=age
        result[f"flow_known_{w}s"]=int(known)
        def delta(col):
            if not known: return np.nan
            diff=s[col].iat[i]-s[col].iat[j]
            return diff if diff>=0 else np.nan
        buy,sell,un=map(delta,("c_trade_buy","c_trade_sell","c_trade_unknown"))
        qty=buy+sell+un
        result[f"flow_imbalance_{w}s"]=side*(buy-sell)/qty if qty>0 else np.nan
        result[f"flow_unknown_fraction_{w}s"]=un/qty if qty>0 else np.nan
        result[f"flow_total_{w}s"]=np.log1p(qty)
        add,remove,matched,post=[delta(k+"_"+defense) for k in
            ("c_add","c_remove","c_matched_fill_remove","c_post_trade_add")]
        total=add+remove
        result[f"flow_add_remove_{w}s"]=(add-remove)/total if total>0 else np.nan
        result[f"flow_post_add_{w}s"]=np.log1p(post)
        result[f"flow_matched_remove_{w}s"]=np.log1p(matched)
    return result


def price_features(day,lo,idx,prior,now,entry,o,cfg,qsize):
    side=entry.side
    mark=day.bid if side==1 else day.ask
    p=mark[idx];risk=entry.risk_unit
    bid_qty,ask_qty=qsize[0][idx],qsize[1][idx]
    pos=side*(mark[lo+prior]-entry.entry_price)
    res=dict(breach_px=p,penetration_R=side*(entry.stop_level-p)/risk,
             breach_spread=day.ask[idx]-day.bid[idx],current_pnl_R=pos[-1]/risk,
             peak_R=pos.max()/risk,giveback_R=(pos.max()-pos[-1])/risk,
             elapsed_s=(now-o.decision_ns-entry.entry_offset_ns)/NS,
             depth_top=side*(bid_qty-ask_qty)/(bid_qty+ask_qty) if bid_qty+ask_qty else np.nan,
             depth_top_total=np.log1p(bid_qty+ask_qty),side=side,
             is_return=int(entry.entry_mode=="return"),risk_unit=risk,upper=o.upper,lower=o.lower)
    mid=(day.bid[idx]+day.ask[idx])/2
    for w in cfg["price_windows_s"]:
        past=now-w*NS
        j=np.searchsorted(day.t_ns,past,"right")-1
        known=j>=0 and day.segment[j]==day.segment[idx] and past-day.t_ns[j]<=day.max_gap_s*NS
        res[f"drift_{w}s"]=side*(mid-(day.bid[j]+day.ask[j])/2)/risk if known else np.nan
        res[f"n_quote_rows_{w}s"]=np.log1p(idx-j) if known else np.nan
    for col in ("width","iterations","half_crossings","center_crossings","position_frac",
                "low_shift_frac","high_shift_frac","path_efficiency","outside_fraction",
                "ny_local_second","london_local_second","shanghai_local_second"):
        res[col]=getattr(o,col)
    return res


def day_build(args):
    date,base,out,cfg=args
    p=base/"days"/date
    origins=pd.read_parquet(p/"origins.parquet").set_index("origin_id")
    entries=pd.read_parquet(p/"entries.parquet")
    old=pd.read_parquet(p/"outcomes.parquet",filters=[("policy_id","in",[0,1])]).set_index(["entry_id","policy_id"])
    day=episodes.load_native(date)
    sz=pq.read_table(day.source,columns=["bid_size","ask_size"])
    qsize=(sz["bid_size"].to_numpy(),sz["ask_size"].to_numpy())
    secpath=Path(day.source).with_name("seconds.parquet")
    book,pubs,book_seg=second_book(secpath,cfg["late_seconds_age_s"])
    boundaries=np.r_[0,np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)]
    xs,ys,eligibility=[],[],[]
    for e in entries[entries.entry_status==1].itertuples(index=False):
        o=origins.loc[e.origin_id]
        section=np.searchsorted(boundaries,o.quote_index,"right")-1
        lo,hi=boundaries[section:section+2]
        arrival=int(o.decision_ns)+int(e.entry_offset_ns)
        deadline=arrival+540*NS
        # Limit to enough native future to prove coverage, independent of eventual exit.
        hi=min(hi,np.searchsorted(day.t_ns,deadline+6*NS,"right"))
        ts,bid,ask=day.t_ns[lo:hi],day.bid[lo:hi],day.ask[lo:hi]
        kind,now,i,path=first_stop(ts,bid,ask,arrival,deadline,e.side,e.stop_level,e.target_level)
        eligibility.append(dict(entry_id=e.entry_id,origin_id=e.origin_id,date=date,kind=kind))
        fixed=old.loc[(e.entry_id,0)]
        if fixed.status==1 and fixed.reason==4:
            if kind!="BREACH" or int(fixed.exit_offset_ns)!=now-int(o.decision_ns)+100_000_000:
                raise RuntimeError("Inconsistent first breach on "+str(e.entry_id))
        if kind!="BREACH": continue
        src_idx=lo+i
        state=price_features(day,lo,src_idx,path,now,e,o,cfg,qsize)
        state.update(flow_features(book,pubs,book_seg,now,day.epoch[src_idx],e.side,cfg))
        if state["flow_available_ns"]>now: raise RuntimeError("Future MBO")
        state.update(entry_id=e.entry_id,origin_id=e.origin_id,date=date,split=e.split,
                     prior_nine_date=e.prior_nine_date,canonical=(e.entry_id%4==canonical(e.origin_id)),
                     decision_ns=int(o.decision_ns),entry_ns=arrival,breach_ns=now,epoch=int(day.epoch[src_idx]))
        xs.append(state)
        risk=e.risk_unit
        variants=np.array([[g, .5*risk if cap=="0.5R" else cap,-1,0,np.nan,0]
                           for _,g,cap in cfg["guards"]])
        for target_frac in cfg["target_caps_fraction"]:
            edge=o.lower if e.side==1 else o.upper
            target=snap(edge+e.side*target_frac*o.width,.10)
            for latency in cfg["stress_latency_ms"]:
                result=kernel.run_exits(ts,bid,ask,int(o.decision_ns),e.entry_offset_ns,e.side,
                                       e.entry_price,target,e.stop_level,540,risk,variants,latency)
                if target_frac==.50 and latency==100:
                    for gi,pi in ((0,0),(2,1)):
                        baseline=old.loc[(e.entry_id,pi)]
                        for ci,field in ((0,"status"),(3,"net"),(4,"mae"),(5,"mfe"),(6,"giveback"),(11,"reason")):
                            if not np.isclose(baseline[field],result[gi,ci],rtol=0,atol=1e-8,equal_nan=True):
                                raise RuntimeError(f"Counterfactual drift {e.entry_id} {field}")
                for (guard,*_),v in zip(cfg["guards"],result):
                    ys.append(dict(entry_id=e.entry_id,date=date,guard=guard,target_fraction=target_frac,
                                   latency_ms=latency,status=int(v[0]),reason=int(v[11]),net=v[3],
                                   mae=v[4],mfe=v[5],giveback=v[6],hold_s=v[2]))
    dest=out/"days"/date;dest.mkdir(exist_ok=False)
    pd.DataFrame(eligibility).to_parquet(dest/"admission.parquet",index=False)
    if xs:
        pd.DataFrame(xs).to_parquet(dest/"states.parquet",index=False)
        pd.DataFrame(ys).to_parquet(dest/"payoffs.parquet",index=False)
    return dict(date=date,source_sha256=day.source_sha256,seconds_sha256=sha256(secpath),
                fills=len(eligibility),breaches=len(xs))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    cfg=json.loads((HERE/"stop_protocol.json").read_text())
    run=args.study;out=args.out
    dates=json.loads((run/"receipt.json").read_text())["dates"]
    if any(d>=episodes.DEVELOPMENT_END for d in dates): raise ValueError("Development dates only")
    (out/"days").mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",cfg)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        counts=list(ex.map(day_build,[(d,run,out,cfg) for d in dates]))
    from .build import consolidate
    for table in ("admission","states","payoffs"): consolidate(out,dates,table)
    write_json(out/"receipt.json",dict(status="STATES_BUILT",dates=dates,days=counts,code_sha256=sha256(Path(__file__)),
        parent_receipt_sha256=sha256(run/"receipt.json"),tables_sha256={t:sha256(out/(t+".parquet")) for t in ("admission","states","payoffs")}))


if __name__=="__main__":
    main()
