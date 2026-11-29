"""Transfer a fixed GC session policy to long spot bars and measure the cost of coarser clocks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

from .legacy import HERE, RESULT
from .coverage import bounds
from experiments.session_poi_profile.build import boundaries


SAVE=RESULT/"phase_range_transfer"
MIN=60000
PHASE=("Asia","London","Overlap","NY")
ERAS=(("2013_18","2013-01-01","2018-12-31"),("2019_21","2019-01-01","2021-12-31"),
      ("2022_24","2022-01-01","2024-12-31"),("late_2025","2025-01-01","2026-03-31"),
      ("spring","2026-04-01","2026-05-31"),("summer","2026-06-01","2026-09-01"),
      ("september","2026-09-02","2026-09-10"))


@njit
def first(t,o,h,l,c,prev,start,stop,cut,last_order,center,only_close):
    # Negative values are auditable: -1 no offer, -2 missing history, -3 unknown approach.
    for j in range(start,stop):
        if t[j] >= last_order:
            if cut+(j-start)*MIN<last_order:
                return -2,0
            break
        if t[j] != cut+(j-start)*MIN:
            return -2,0
        touch=abs(c[j]-center)<=.75000001 if only_close else l[j]<=center+.75000001 and h[j]>=center-.75000001
        if not touch:
            continue
        if j<16 or t[j]-t[j-16]!=16*MIN:
            return -2,0
        approach=0
        if not only_close and abs(o[j]-center)>.75000001:
            approach=1 if o[j]<center else -1
        else:
            for k in range(j-1,max(-1,j-31),-1):
                if t[j]-t[k]!=(j-k)*MIN:
                    break
                if abs(c[k]-center)>.75000001:
                    approach=1 if c[k]<center else -1
                    break
        if not approach:
            return -3,0
        return j,approach
    if stop==start or t[stop-1]+MIN<last_order:
        return -2,0
    return -1,0


@njit
def outcome(t,o,h,l,c,j,deadline,center,width,side,fee):
    # Midpoint convention with synthetic half-spread fee. No intrabar interpolation for cash in the close-of-bar account.
    enter=j+1
    if enter>=len(t) or t[enter]!=t[j]+MIN or t[enter]>=deadline:
        return np.nan,np.nan,np.nan,0,0
    paid=o[enter]+side*fee
    for k in range(enter,len(t)):
        if t[k]!=t[enter]+(k-enter)*MIN:
            return np.nan,np.nan,np.nan,0,0
        at_open=o[k]-side*fee
        change=side*(at_open-center)
        if t[k]>=deadline or abs(change)>=width-1e-8:
            money=side*(at_open-paid)
            return money,money,money,0,k
        high=h[k]-side*fee
        low=l[k]-side*fee
        tp=high>=center+width-1e-8 if side>0 else low<=center-width+1e-8
        sl=low<=center-width+1e-8 if side>0 else high>=center+width-1e-8
        if tp or sl:
            if k+1>=len(t) or t[k+1]!=t[k]+MIN:
                return np.nan,np.nan,np.nan,0,0
            causal=side*(o[k+1]-side*fee-paid)
            gain=side*(center-paid)+width
            loss=side*(center-paid)-width
            return causal,loss if sl else gain,gain if tp else loss,int(tp and sl),k+1
    return np.nan,np.nan,np.nan,0,0


def raw_spot():
    fields=["timestamp_ms","open","high","low","close"]
    raw=pd.read_csv(HERE/"data/raw/ctrader/OHLC/xauusd_m1_full.csv",usecols=fields)
    t=raw.timestamp_ms.to_numpy()
    assert (np.diff(t)>0).all()
    # Include weekday source dates; a partial Sunday alone is not a tradable day in these phases.
    date=pd.DatetimeIndex(pd.to_datetime(np.unique(t//86400000),unit="D"))
    dates=date[date.weekday<5].strftime("%Y-%m-%d")
    return raw[fields],list(dates)


def native_minutes():
    from experiments.sixhour_flow.features import market_folder
    paths=sorted((RESULT.parents[1]/"sixhour_flow/canonical/quarter_check/days").glob("*.parquet"))
    frames=[]
    for p in paths:
        folder=market_folder(p.stem)
        if p.stem=="2026-07-03":
            folder=RESULT.parents[1]/"sixhour_flow/july03/map"/p.stem
        f=pd.read_parquet(folder/"seconds.parquet",columns=["t","bid","ask","seg"])
        f["mid"]=((f.bid+f.ask)*.5).where(f.seg>=0)
        buckets=f.groupby(f.t//(MIN*10**6)).mid.agg(["first","max","min","last","count"])
        buckets.loc[buckets["count"]<59,["first","max","min","last"]]=np.nan
        buckets=buckets.dropna().rename(columns={"first":"open","max":"high","min":"low","last":"close"})
        buckets["timestamp_ms"]=buckets.index.to_numpy()*MIN
        frames.append(buckets[["timestamp_ms","open","high","low","close"]])
    return pd.concat(frames,ignore_index=True).sort_values("timestamp_ms"),[p.stem for p in paths]


def registry(raw,dates,venue):
    t,o,h,l,c=(np.asarray(raw[k]) for k in ("timestamp_ms","open","high","low","close"))
    records=[]
    for dt in dates:
        clocks=boundaries(dt)//10**6
        last_entry=pd.Timestamp(dt+" 15:30",tz="America/New_York").value//10**6
        idx=t.searchsorted(clocks)
        for phase in (1,2,3):
            p,a,z=idx[phase-1:phase+2]
            span=(clocks[phase]-clocks[phase-1])//MIN
            ready=(a-p)>=.985*span and a>p
            hi=h[p:a].max() if ready else np.nan
            lo=l[p:a].min() if ready else np.nan
            width=(hi-lo)*.25
            for kind in ("edge","interior"):
                for organizer,closed in (("close",True),("range",False)):
                    row=dict(venue=venue,day=dt,phase=PHASE[phase],kind=kind,organizer=organizer,
                             previous_range=4*width,coverage=(a-p)/span,signal_ms=np.nan,side=0)
                    if not ready or width<1.:
                        records.append(dict(row,status="known_skip_prior_range"))
                        continue
                    offers=[]
                    uncertain=[]
                    for sign in (1,-1):
                        center=(hi if sign>0 else lo)-(sign*width if kind=="interior" else 0.)
                        j,side=first(t,o,h,l,c,p,a,z,clocks[phase],min(last_entry,clocks[phase+1])-MIN,center,closed)
                        if j>=0:
                            offers.append((j,side,center,sign))
                        elif j<-1:
                            uncertain.append(j)
                    if not offers:
                        records.append(dict(row,status="unknown_contact" if uncertain else "no_contact"))
                        continue
                    offers.sort()
                    j,side,center,sign=offers[0]
                    if len(offers)>1 and j==offers[1][0]:
                        records.append(dict(row,status="ambiguous_first_edge"))
                        continue
                    # With a clean prefix up to the selected first, the other edge cannot have disappeared
                    # due to a later missing minute. A missing approach in an earlier bar remains unknown.
                    unresolved_earlier=False
                    if uncertain:
                        for other_sign in (1,-1):
                            if other_sign==sign:
                                continue
                            other=(hi if other_sign>0 else lo)-(other_sign*width if kind=="interior" else 0.)
                            k,_=first(t,o,h,l,c,p,a,j+1,clocks[phase],t[j]+MIN,other,closed)
                            unresolved_earlier=(k<-1)
                    if unresolved_earlier:
                        records.append(dict(row,status="unknown_other_edge"))
                        continue
                    row.update(status="offered",signal_ms=int(t[j]+MIN),side=side,center=center,outward=sign,
                               phase_end_ms=clocks[phase+1])
                    for action,direction in (("pass",side),("reflect",-side)):
                        cash,low,high,both,exit_idx=outcome(t,o,h,l,c,j,clocks[phase+1],center,width,direction,.225)
                        row.update({action:cash,action+"_lo":low,action+"_hi":high,action+"_both":both,
                                    action+"_exit":int(t[exit_idx]) if exit_idx else np.nan})
                    records.append(row)
    return pd.DataFrame(records)


def metrics(allrows):
    records=[]
    for keys,table in allrows.groupby(["venue","kind","organizer"]):
        for name,plan in (("fixed",{"London":"reflect","NY":"pass"}),("opposite",{"London":"pass","NY":"reflect"}),
                          ("all_pass",{"London":"pass","NY":"pass"}),("all_reflect",{"London":"reflect","NY":"reflect"})):
            g=table[table.phase.isin(plan)].copy()
            g["cash"]=0.
            g["low"]=0.
            g["high"]=0.
            g["both"]=0
            for ph,branch in plan.items():
                rows=g.phase.eq(ph)&g.status.eq("offered")
                for dst,src in (("cash",branch),("low",branch+"_lo"),("high",branch+"_hi"),("both",branch+"_both")):
                    g.loc[rows,dst]=g.loc[rows,src]
            unsupported=~g.status.isin(["known_skip_prior_range","no_contact","offered"])
            g.loc[unsupported,["cash","low","high"]]=np.nan
            for era,start,end in ERAS:
                sel=g[g.day.between(start,end)]
                if not len(sel):
                    continue
                valid=sel.groupby("day").cash.count()==2
                daily=sel.groupby("day")[["cash","low","high"]].sum().where(valid,axis=0)
                weeks=pd.to_datetime(daily.index).to_period("W")
                w=daily.groupby(weeks).sum().where(daily.cash.groupby(weeks).count()==daily.cash.groupby(weeks).size(),axis=0)
                lo,hi=bounds(w.cash)
                records.append(dict(venue=keys[0],kind=keys[1],organizer=keys[2],policy=name,era=era,
                        dates=len(daily),known_dates=int(valid.sum()),orders=int((sel.status=="offered").sum()),
                        two_entries_dates=(sel[sel.status=="offered"].groupby("day").size()>=2).sum(),
                        known_net=daily.cash.sum(),cash_median_week=w.cash.median(),positive_weeks=(w.cash>0).sum(),
                        weeks=len(w),known_weeks=w.cash.count(),calendar_low=lo,calendar_high=hi,
                        barrier_low_median=w.low.median(),barrier_high_median=w.high.median(),both_same_minute=sel.both.sum(),
                        worst_day=daily.cash.min(),removed_best3=daily.cash.sum()-daily.cash.nlargest(3).sum()))
    return pd.DataFrame(records)


def run(refresh=False):
    SAVE.mkdir(exist_ok=True)
    parts=[]
    for tag,load in (("spot_M1_mid_scenario",raw_spot),("GC_seconds_to_M1_mid_scenario",native_minutes)):
        target=SAVE/(tag+".parquet")
        if target.is_file() and not refresh:
            x=pd.read_parquet(target)
        else:
            raw,dates=load()
            x=registry(raw,dates,tag)
            x.to_parquet(target,index=False)
        parts.append(x)
        print(tag,len(x),flush=True)
    f=pd.concat(parts,ignore_index=True)
    metrics(f).to_csv(SAVE/"scores.csv",index=False)
    print(f.groupby(["venue","organizer","status"]).size().to_string(),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--refresh",action="store_true")
    run(p.parse_args().refresh)
