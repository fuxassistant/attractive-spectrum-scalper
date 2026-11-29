"""Replay the frozen GC phase map on independent, one-ounce cTrader native books."""
import json
import numpy as np
import pandas as pd

from .phase_range_minutes import SAVE,PHASE
from experiments.sixhour_forward.spot_native import materialize,DEST as NATIVE
from experiments.sixhour_forward.gru_spot.market import WEEKS
from experiments.session_poi_profile.build import boundaries
from experiments.landmark_level_routes.paths import index_at,NS
from experiments.sixhour_flow.edge_first import native_range
from experiments.sixhour_flow.poc import execute


def grid_bounds(t,mid,seg,left,right):
    marks=np.arange(left,right,NS)
    ix=np.searchsorted(t,marks,side="right")-1
    k=np.maximum(ix,0)
    ok=(ix>=0)&(marks<=t[-1])&(marks-t[k]<=15*NS)&(seg[k]>=0)
    if not ok.any():
        return np.nan,np.nan,0.
    prices=mid[k[ok]]
    return prices.min(),prices.max(),ok.mean()


def first_signal(book,start,end,latest,center):
    raw,t,b,a,seg=book
    mid=(a+b)/20.
    left=index_at(raw,t,seg,start)
    if left<0:
        return "missing_phase_start",None
    limit=min(end,latest)
    right=t.searchsorted(limit,side="left")
    hit=np.flatnonzero(np.abs(mid[left:right]-center)<=.75000001)
    bad=np.flatnonzero(seg[left:right]!=seg[left])
    if len(bad) and (not len(hit) or bad[0]<=hit[0]):
        return "lost_before_touch",None
    if not len(hit):
        k=index_at(raw,t,seg,limit-1)
        return ("no_touch" if k>=0 and seg[k]==seg[left] else "lost_before_touch"),None
    i=left+hit[0]
    when=max(start,int(t[i]))
    past=index_at(raw,t,seg,when-960*NS)
    if past<0 or seg[past]!=seg[i] or when+200_000_000>=end:
        return "not_admitted",when
    lo,hi=t.searchsorted([when-1800*NS,when],side="left")
    outside=np.flatnonzero((np.abs(mid[lo:hi]-center)>.75000001)&(seg[lo:hi]==seg[i]))
    if not len(outside):
        return "unknown_approach",when
    toward=1 if mid[lo+outside[-1]]<center else -1
    return "offered",(when,toward,center)


def value(book,depth,when,side,end,center,width,lag):
    # The trigger uses observable best executable side. The money uses depth-weighted fills for one ounce.
    cash,exit_ns,reason=execute(*book,when,side,end,center,width,width,False,lag)
    if not np.isfinite(cash):
        return np.nan,-1,-1
    t=book[1]
    i=t.searchsorted(when+lag,"right")-1
    j=t.searchsorted(exit_ns,"right")-1
    paid=depth[i,1 if side>0 else 0]
    done=depth[j,0 if side>0 else 1]
    flow=side*(done-paid)
    assert np.isnan(flow) or flow<=cash+1e-7
    return flow,exit_ns,reason


def day_run(day,week):
    book,depth,facts=materialize(NATIVE/week,day)
    raw,t,b,a,seg=book
    mid=(b+a)/20.
    clocks=boundaries(day)
    last=pd.Timestamp(day+" 15:30",tz="America/New_York").value
    output=[]
    for k in (1,2,3):
        prev,start,end=clocks[k-1:k+2]
        sampled=grid_bounds(t,mid,seg,prev,start)
        full=native_range(t,mid,seg,prev,start)
        for source,prices in (("second_grid",sampled),("exact_state",full)):
            for kind in ("edge","interior"):
                row=dict(date=day,week=week,phase=PHASE[k],source=source,kind=kind,
                         previous_observed=sampled[2],status="prior_coverage",signal_ns=np.nan)
                if prices is None or sampled[2]<.985 or sampled[1]-sampled[0]<4.:
                    output.append(row)
                    continue
                lo,hi=prices[:2]
                width=(hi-lo)*.25
                row.update(low=lo,high=hi,width=width)
                offers=[]
                missing=[]
                for outward in (1,-1):
                    center=(hi if outward>0 else lo)-(outward*width if kind=="interior" else 0.)
                    status,info=first_signal(book,start,end,last,center)
                    if status=="offered":
                        offers.append((*info,outward))
                    elif status in ("missing_phase_start","lost_before_touch"):
                        missing.append(status)
                if not offers:
                    row["status"]=missing[0] if missing else "no_admitted_first"
                    output.append(row)
                    continue
                when,direction,center,outward=min(offers,key=lambda rec:(rec[0],rec[3]))
                row.update(status="offered",signal_ns=int(when),toward=direction,center=center,outward=outward)
                for choice,side in (("pass",direction),("reflect",-direction)):
                    for latency in (0,100,350):
                        v,stamp,reason=value(book,depth,when,side,end,center,width,latency*10**6)
                        row[f"{choice}_{latency}"]=v
                        if latency==100:
                            row[choice+"_closed_ns"]=stamp
                            row[choice+"_reason"]=reason
                output.append(row)
    return output


def summarize(f):
    days=[]
    summaries=[]
    for (source,kind),frame in f.groupby(["source","kind"]):
        for name,ld,ny in (("fixed","reflect","pass"),("opposite","pass","reflect"),
                           ("always_pass","pass","pass"),("always_reflect","reflect","reflect")):
            for latency in (0,100,350):
                for fee in (0.,.25):
                    s=frame[frame.phase!="Overlap"].copy()
                    s["cash"]=0.
                    for ph,action in (("London",ld),("NY",ny)):
                        mask=s.phase.eq(ph)&s.status.eq("offered")
                        s.loc[mask,"cash"]=s.loc[mask,f"{action}_{latency}"]-fee
                    for coverage in ("operational","full_record","skip_after_feed_loss"):
                        v=s.cash.copy()
                        # Irrecoverable current-session holes can hide the first touch. Missing prior market can
                        # be an explicit no-trade condition online, though it leaves the counterfactual unobserved.
                        missing=s.status.isin(["lost_before_touch","missing_phase_start"]) & (coverage!="skip_after_feed_loss")
                        if coverage=="full_record":
                            missing|=s.status.eq("prior_coverage")&s.previous_observed.lt(.985)
                        v[missing]=np.nan
                        d=v.groupby(s.date).agg(["sum","size","count"])
                        d["net"]=d["sum"].where(d["count"]==d["size"])
                        d["orders"]=s.status.eq("offered").groupby(s.date).sum()
                        d["week"]=s.groupby("date").week.first()
                        tags=dict(source=source,kind=kind,policy=name,latency_ms=latency,spot_rt=fee,coverage=coverage)
                        w=d.groupby("week").net.agg(["sum","count","size"])
                        weeks=w["sum"].where(w["count"]==w["size"])
                        from .coverage import bounds
                        low,high=bounds(weeks)
                        summaries.append(dict(**tags,days=len(d),known=d.net.count(),net=d.net.sum(),orders=d.orders.sum(),
                                              days_two=(d.orders>=2).sum(),weeks=len(w),known_weeks=weeks.count(),
                                              median=weeks.dropna().median() if weeks.notna().any() else np.nan,
                                              calendar_low=low,calendar_high=high,
                                              green_days=(d.net>0).sum(),worst_day=d.net.min()))
                        days.append(d[["net","orders","week"]].reset_index().assign(**tags))
    pd.concat(days).to_csv(SAVE/"native_spot_days.csv",index=False)
    pd.DataFrame(summaries).to_csv(SAVE/"native_spot_scores.csv",index=False)


if __name__=="__main__":
    SAVE.mkdir(exist_ok=True)
    records=[]
    for week in WEEKS:
        for day in pd.date_range(week,periods=5).strftime("%Y-%m-%d"):
            records.extend(day_run(day,week))
        print(week,len(records),flush=True)
    data=pd.DataFrame(records)
    data.to_parquet(SAVE/"native_spot.parquet",index=False)
    summarize(data)
