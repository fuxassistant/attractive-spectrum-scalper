"""Independent native-lattice and one-level FIFO checks of the v2 wall-to-exit tape."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .passive_native_audit import fifo,raw_tape
from .quote_null_verify import reconstruct
from .verify import Checks,_sources,_sha,ROOT
from .quote_null_data import write_json

NS=10**9
LAG=100_000_000


def excursion(t,mark,start,paid,stop,closed,side,passive):
    first=t.searchsorted(start,"right")-1
    last=t.searchsorted(stop,"left" if passive else "right")
    seq=t[first:last];values=mark[first:last]
    if len(seq):
        ix=np.r_[np.flatnonzero(np.diff(seq)!=0),len(seq)-1];values=values[ix]
    v=np.r_[0.,side*(values-paid),side*(closed-paid)]
    return float(-v.min()),float(np.max(np.maximum.accumulate(v)-v))


def audit(base,out,dates):
    if min(dates)>="2026-03-01" and max(dates)<"2026-05-01":
        period="eval"
        for version in (1,2):
            policy=base/f"resting_policy_v{version}"
            frozen=json.loads((policy/"seal.json").read_text())
            if frozen["decisions"]!=_sha(policy/"choices.parquet"):raise ValueError("Invalid frozen portfolio")
        cat=_sources({"start_date":"2026-03-01","end_exclusive":"2026-05-01"})
    elif min(dates)>="2025-10-01" and max(dates)<"2026-03-01":
        period="train"
        cat=_sources({"start_date":"2025-10-01","end_exclusive":"2026-03-01"})
    else:
        raise ValueError("Spot-check dates must belong to the same declared period")
    members={m["key"]:m for m in json.loads((ROOT/"data/derived/full_mbo_v1/run_config.json").read_text())["members"]}
    check=Checks();examples=[];keys=["origin_id","side","inset","ttl"]
    for date in dates:
        rawpath=ROOT/cat[date]["market"]/"quotes.parquet";cap=cat[date]["entry"]
        q=pd.read_parquet(rawpath,columns=["source_ordinal","available_ns","bid_nano","ask_nano","valid","epoch"])
        t,bid,ask,starts,ends,_=reconstruct(q,date,"real")
        ords=q.source_ordinal.to_numpy()
        raw=raw_tape(members[cap["member_key"]],cap,q,check)
        old=pd.read_parquet(base/f"resting_{period}_v1"/"days"/(date+".parquet"),columns=keys+["entry_limit","stop_level","target_level"])
        new=pd.read_parquet(base/f"resting_{period}_v2"/"days"/(date+".parquet")).merge(old,on=keys,suffixes=("","_old"))
        changes=np.zeros(len(new),bool)
        for name in ["entry_limit","stop_level","target_level"]:changes|=abs(new[name]-new[name+"_old"])>.05
        new["stratum"]=np.where(new.entry_status==1,new.exit_proof+"|"+new.entry_proof,new.entry_proof)
        chosen=new.assign(change=changes).groupby(["stratum","change"],sort=True).head(1)
        for row in chosen.itertuples(index=False):
            origin=int(row.origin_id*NS);start=origin+LAG;end=origin+int(row.ttl*NS)
            grid=origin+np.arange(-360,-180,dtype=np.int64)*NS
            market=t.searchsorted(grid,"right")-1
            half=bid[market]+ask[market];lo=int(half.min());hi=int(half.max());w=hi-lo
            i=t.searchsorted(origin,"right")-1;mid=int(bid[i]+ask[i])
            side=int(row.side);edge=lo if side==1 else hi
            exact=lambda fraction:round((Fraction(edge)+side*w*fraction)/2)
            pt=exact(Fraction(1,2));st=exact(-Fraction(1,10))
            st=min(st,exact(0)-1) if side==1 else max(st,exact(0)+1)
            entry=exact(Fraction(int(round(row.inset*100)),100))
            check("independent_fraction_prices",[entry==round(row.entry_limit*10),pt==round(row.target_level*10),st==round(row.stop_level*10)])
            check("historical_raw_width_and_nearest",[abs(row.width-w/20)<1e-8, bool(row.near)==(side==(1 if mid-lo<=hi-mid else -1))])
            check("initial_crossing",bool(row.at_or_beyond_origin)==(side*(mid-2*entry)<=0))
            segment=starts.searchsorted(i,"right")-1;support=int(t[ends[segment]-1])
            j=t.searchsorted(start,"right")-1
            reject=start<=support and (entry>=ask[j] if side==1 else entry<=bid[j])
            if reject:en,when="post_reject",-1
            elif start>support:en,when="unknown",-1
            else:
                en,when,ahead=fifo(raw,ords,t,start,end,side,entry*100_000_000)
                if when>support or en=="expired" and support<end:en,when="unknown",-1
                if when>=0:check("independent_fifo_ahead",row.ahead==ahead)
            check("independent_fifo_entry",[en==row.entry_proof,when==row.fill_ns],[date,row.origin_id,en,row.entry_proof])
            item=dict(date=date,origin_id=int(row.origin_id),side=side,inset=float(row.inset),ttl=int(row.ttl),
                      altered_bracket=bool(row.change),entry=en,fill_ns=int(when),exit=row.exit_proof)
            examples.append(item)
            if when<0:continue
            first=t.searchsorted(when,"right")-1;deadline=when+540*NS
            last=t.searchsorted(min(support,deadline),"right")
            stamp=t[first:last];mark=bid if side==1 else ask
            ix=np.r_[np.flatnonzero(np.diff(stamp)!=0),len(stamp)-1];mm=mark[first:last][ix];stamp=stamp[ix]
            stop=np.flatnonzero(side*(mm-st)<=0);profit=np.flatnonzero(side*(mm-pt)>=0)
            breach=max(when,int(stamp[stop[0]])) if len(stop) else deadline
            touch=max(when,int(stamp[profit[0]])) if len(profit) else deadline
            active_end=min(deadline,min(breach,touch)+LAG)
            if active_end<=support:
                px=mark[t.searchsorted(active_end,"right")-1]
                mae,dd=excursion(t,mark,when,entry,active_end,px,side,False)
                exp=[(side*(int(px)-entry)-3)/10.,mae/10,dd/10]
                check("aggressive_hard_restored",np.isclose(exp,[row.active_net,row.active_mae,row.active_dd],atol=1e-8))
            else:check("aggressive_gap_kept_unknown",np.isnan(row.active_net))
            submit=when+LAG;finish=-1;paid=np.nan;reason="unknown"
            if breach==when:finish=submit;reason="stop_at_fill"
            elif submit<=support:
                px=mark[t.searchsorted(submit,"right")-1]
                if side*(px-pt)>=0:finish=submit;paid=px;reason="marketable_tp"
                else:
                    cancel=min(deadline-LAG,breach+LAG)
                    ex,utc,_=fifo(raw,ords,t,submit,cancel,-side,pt*100_000_000)
                    if utc>=0 and utc<=support:finish=utc;paid=pt;reason="queue_"+ex
                    elif ex!="unknown" and cancel+LAG<=support:
                        finish=cancel+LAG;reason="cancel_then_market" if breach<deadline else "scheduled_market"
            if finish>support:finish=-1;reason="unknown"
            check("resting_reason_and_clock",[row.exit_proof==reason,row.exit_ns==finish],[date,row.origin_id,reason,row.exit_proof])
            if finish>=0:
                if not np.isfinite(paid):paid=int(mark[t.searchsorted(finish,"right")-1])
                mae,dd=excursion(t,mark,when,entry,finish,paid,side,reason.startswith("queue_"))
                exp=[paid/10.,(side*(paid-entry)-3)/10.,mae/10.,dd/10.]
                check("resting_cash_and_open_risk",np.isclose(exp,[row.exit_px,row.rest_net,row.rest_mae,row.rest_dd],atol=1e-8))
            else:check("gap_before_liquidation",np.isnan(row.rest_net))
        print("native exact",date,len(chosen),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    record=dict(status=check.record(),period=period,dates=dates,source=_sha(Path(__file__)),cases=examples)
    name="native_exact.json" if period=="train" else "native_exact_eval.json"
    write_json(out/name,record)
    if check.failed:raise ValueError(check.record())


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument("base",type=Path);arg.add_argument("out",type=Path)
    arg.add_argument("--dates",nargs="+",required=True);args=arg.parse_args();audit(args.base,args.out,args.dates)
