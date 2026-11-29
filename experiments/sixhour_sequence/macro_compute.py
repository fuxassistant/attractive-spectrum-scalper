"""Causal schedule deadlines and quote-shock comparisons on verified native GC sessions."""
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from .dataset import OUT,RES
from .macro_schedule import overlay,releases


RULES={"flatten1s":(1,60),"flatten5m":(300,300)}


def calendar():
    old=pd.read_csv(RES/"session_poi_profile/sessions.csv",usecols=["day","split"])
    sep=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    return pd.concat([old,sep],ignore_index=True).sort_values("day").reset_index(drop=True)


def risk_window(data,anchor,span,after):
    raw,t,b,a,seg=data
    start=anchor if after else anchor-span*NS
    grid=start+np.arange(10*span+1,dtype=np.int64)*LAT
    ix=t.searchsorted(grid,"right")-1;ix_raw=raw.searchsorted(grid,"right")-1
    if min(ix[0],ix_raw[0])<0 or grid[-1]>raw[-1] or not np.all(grid-raw[ix_raw]<=15*NS):return {}
    if seg[ix[0]]<0 or not np.all(seg[ix]==seg[ix[0]]):return {}
    bb=b[ix]/10.;aa=a[ix]/10.;mid=(bb+aa)/2
    working=np.r_[bb[:-1]-bb[1:],aa[1:]-aa[:-1]]
    return dict(midrange=np.ptp(mid),max_spread=(aa-bb).max(),median_spread=np.median(aa-bb),
                max_100ms_exit_move=max(0.,working.max()),
                max_100ms_roundtrip_loss=max((aa[:-1]-bb[1:]).max(),(aa[1:]-bb[:-1]).max()))


def liquidate(data,signal,side,send):
    raw,t,b,a,seg=data
    s=index_at(raw,t,seg,signal);i=index_at(raw,t,seg,signal+LAT);j=index_at(raw,t,seg,send+LAT)
    if s<0 or i<s or j<i or seg[s]!=seg[i] or seg[i]!=seg[j]:
        return np.nan,-1
    pnl=(b[j]-a[i])/10. if side>0 else (b[i]-a[j])/10.
    return pnl,send+LAT


def apply_guard(data,r,schedule,rule,reopen=None):
    """One possible trade. Rebuild the one-position portfolio afterward."""
    cash,end=r.base,r.base_end
    if rule=="no_extension":
        if r.system!="close" and r.kind4==1 and any(r.touch_signal<=x<r.deadline for x in schedule):
            return True,r.pnl4,r.end4,"close_instead_of_extension"
        return True,cash,end,"untouched"
    before,after=RULES[rule] if reopen is None else (1,0)
    for stamp in schedule:
        close_at=stamp-before*NS
        end_blackout=stamp+after*NS if reopen is None else reopen[stamp]
        if close_at<=r.signal<end_blackout:
            return False,np.nan,-1,"skip_signal"
        # An exit already submitted by this deadline keeps its recorded liquidation.
        if r.signal<close_at<r.deadline and (end<0 or end>close_at+LAT):
            if r.signal+LAT>close_at:
                # The opening has been sent. Exit cannot be submitted until the opening fills.
                close_at=r.signal+LAT
            c,e=liquidate(data,r.signal,r.side,close_at)
            return True,c,e,"flatten_open"
    return True,cash,end,"untouched"


def trade_inputs():
    h=pd.read_parquet(OUT/"touch_hold_ledger.parquet")
    columns=["id","day","split","signal","deadline","side","kind4","pnl4","end4","touch_signal"]
    baseline=h[h.radius.eq(3)][columns].copy()
    baseline["system"]="close";baseline["base"]=baseline.pnl4;baseline["base_end"]=baseline.end4
    parts=[baseline]
    for radius in [3,5]:
        g=h[h.radius.eq(radius)][columns+["pnlH","endH"]].rename(columns={"pnlH":"base","endH":"base_end"})
        parts.append(g.assign(system="hold"+str(radius)))
    out=pd.concat(parts,ignore_index=True)
    for c in ["signal","deadline","end4","touch_signal","base_end"]:
        if not pd.api.types.is_integer_dtype(out[c].dtype):
            raise ValueError("Exact nanosecond source required: "+c)
    return out


def run():
    import pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    cal=calendar()
    controls=overlay()
    releases().to_csv(OUT/"macro_source_dates.csv",index=False)
    controls["calendar_present"]=controls.day.isin(cal.day)
    controls["active_schedule"]=controls.calendar_present&controls.advance_before_placebo
    controls.to_csv(OUT/"macro_control_inventory.csv",index=False)
    market=[];changed=[]
    selected=controls[controls.active_schedule]
    origins=trade_inputs()
    for n,(day,clocks) in enumerate(selected.groupby("day"),1):
        data=tape(day)
        for ev in clocks.itertuples():
            for span in [10,60]:
                for period in ["before","after"]:
                    obs=risk_window(data,ev.time_ns,span,period=="after")
                    market.append(dict(day=day,source_day=ev.source_day,family=ev.family,schedule=ev.schedule,
                                time_ns=ev.time_ns,span=span,period=period,known=bool(obs),**obs))
        local=origins[origins.day.eq(day)]
        for name,dates in clocks.groupby("schedule"):
            for set_name,article in [("all",dates),("exclude_discovery",dates[~dates.discovered])]:
                stamps=np.sort(article.time_ns.to_numpy())
                if not len(stamps):continue
                for r in local.itertuples():
                    for rule in [*RULES,"no_extension"]:
                        keep,payout,finish,action=apply_guard(data,r,stamps,rule)
                        if action=="untouched":continue
                        changed.append(dict(id=r.id,day=day,signal=r.signal,split=r.split,system=r.system,
                            schedule=name,set_name=set_name,rule=rule,keep=keep,payout=payout,finish=finish,action=action))
        if n%15==0:print("macro native days",n,flush=True)
    pd.DataFrame(market).to_parquet(OUT/"macro_native_windows.parquet",index=False)
    pd.DataFrame(changed).to_parquet(OUT/"macro_changes.parquet",index=False)
    result=dict(release_count=len(releases()),official_families=releases().family.value_counts().to_dict(),
                calendar_dates=cal.day.nunique(),distinct_real_or_control_days=selected.day.nunique(),
                market_windows=len(market),changed_counterfactuals=len(changed),native_workers=1,
                commission=0,per_order_latency_ms=100)
    (OUT/"macro_compute_receipt.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":run()
