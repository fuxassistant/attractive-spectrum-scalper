"""Event-anchored price bricks for a single delayed market entry into a GC return."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.learn import week_interval
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .events import OUT

MODES=("dip","reverse","clock30")
STEPS=(.5,1.,1.5)


@njit(cache=True,nogil=True)
def search(raw,t,b,a,seg,start,deadline,side,lip20,step,mode,frozen):
    i=index_at(raw,t,seg,start)
    k=index_at(raw,t,seg,start+LAT)
    if min(i,k)<0 or seg[i]!=seg[k]:
        return -1,3
    anchor=b[i]+a[i]
    paid=a[k] if side==1 else b[k]
    level=0
    seen_dip=False
    current=start+LAT
    end=np.searchsorted(t,deadline,"left")
    for j in range(i,k):
        if side*(b[j]+a[j]-lip20)>=0:
            return -1,1
    for j in range(k,end):
        # Timer runs between book updates. At a tie process the new quote first.
        if mode==2 and t[j]>start+30*NS:
            timer_i=index_at(raw,t,seg,start+30*NS)
            if timer_i>=0 and seg[timer_i]==seg[i]:
                return start+30*NS,0
            return -1,3
        if seg[j]!=seg[i]:
            return -1,3
        mid=b[j]+a[j]
        if side*(mid-lip20)>=0:
            return -1,1
        mark=b[j] if side==1 else a[j]
        if frozen and j>=k and side*(mark-paid)<=-20:
            return -1,2
        signed=side*(mid-anchor)
        before=level
        if signed>=level+step:
            level+=((signed-level)//step)*step
        elif signed<=level-step:
            level-=((level-signed)//step)*step
        if mode==0 and level<=-step or mode==1 and seen_dip and level>before:
            # Entry decisions start after the reference entry quote is available.
            return max(t[j],current),0
        seen_dip=seen_dip or level<=-step
        if mode==2 and t[j]==start+30*NS:
            return t[j],0
    if mode==2 and start+30*NS<deadline and index_at(raw,t,seg,start+30*NS)>=0:
        return start+30*NS,0
    last=index_at(raw,t,seg,deadline-1)
    return -1,4 if last>=0 and seg[last]==seg[i] else 3


def day_routes(g):
    data=tape(g.day.iloc[0])
    rows=[]
    for r in g.itertuples():
        lip=r.center-.5*r.side
        initial=evaluate_arm(data,r.stamp,r.side,r.deadline_ns,target=lip)
        assert np.isclose(initial["pnl"],r.lip_pnl,equal_nan=True)
        common=dict(event_id=r.event_id,day=r.day,split=r.split,start=r.stamp,radius=r.radius,baseline=r.lip_pnl)
        rows.append(dict(**common,arm="immediate",signal=r.stamp,end=initial["exit_ns"],pnl=r.lip_pnl,
                         status=initial["status"],trade=True,improvement=0.))
        for mode,method in enumerate(MODES):
            for step in ((1.,) if method=="clock30" else STEPS):
                for fixed in (True,False):
                    stamp,reason=search(*data,r.stamp,r.deadline_ns,r.side,round(lip*20),round(step*20),mode,fixed)
                    name=f"{method}_{step:g}_{'old' if fixed else 'reset'}"
                    if stamp<0 or stamp+LAT>=r.deadline_ns:
                        rows.append(dict(**common,arm=name,signal=-1,end=-1,pnl=0.,trade=False,
                            status=["late","target_before","stop_before","feed_pause","expired"][reason],improvement=np.nan))
                        continue
                    out=evaluate_arm(data,stamp,r.side,r.deadline_ns,target=lip,
                                     stop=initial["stop_px"] if fixed else None)
                    rows.append(dict(**common,arm=name,signal=stamp,end=out["exit_ns"],pnl=out["pnl"],
                        trade=True,status=out["status"],improvement=r.side*(initial["entry_px"]-out["entry_px"])))
    return rows


def account(g):
    active=[]
    for _,day in g[g.trade].groupby("day"):
        busy=-1
        for r in day.sort_values(["signal","event_id"]).itertuples():
            if r.signal<busy:
                continue
            active.append(r)
            busy=r.end if np.isfinite(r.pnl) else np.iinfo(np.int64).max
    return pd.DataFrame(active,columns=g.columns.insert(0,"Index"))


def summarize(f):
    coverage=pd.read_csv(OUT.parent/"adaptive_poi_route/coverage.csv")
    scores=[]
    for (split,radius),g in f.groupby(["split","radius"]):
        dates=coverage[coverage.split==split].day
        base=g[g.arm=="immediate"]
        def daily(book):
            agg=book.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
            return agg["sum"].where(agg["size"]==agg["count"])
        original=daily(account(base))
        for arm,part in g.groupby("arm"):
            led=account(part)
            series=daily(led)
            delta=series-original
            lo,hi,_=week_interval(delta)
            scores.append(dict(split=split,radius=radius,arm=arm,origins=len(part),signals=part.trade.sum(),
                target_before=(part.status=="target_before").sum(),stop_before=(part.status=="stop_before").sum(),
                feed_pause=(part.status=="feed_pause").sum(),orders=len(led),unknown=led.pnl.isna().sum(),
                takes=(led.status=="TAKE").sum(),stops=(led.status=="STOP").sum(),net=series.sum(min_count=len(series)),
                settled=led.pnl.sum(),mean_better_entry=led.improvement.mean(),wait_s=((led.signal-led.start)/NS).median(),
                delta_complete=delta.sum(),delta_days=delta.count(),avg_delta_ci_low=lo,avg_delta_ci_high=hi,
                skipped_base=part.loc[~part.trade,"baseline"].sum(),
                filled_pair_delta=(part.loc[part.trade,"pnl"]-part.loc[part.trade,"baseline"]).sum()))
    pd.DataFrame(scores).to_csv(OUT/"delayed_entry_scores.csv",index=False)


def audit_decisions(f):
    """Attribute changes on hypothetical noncompeting signals and verify time ordering."""
    entered=f[f.trade]
    assert (entered.signal>=entered.start).all()
    assert (entered.loc[entered.pnl.notna(),"end"]>=entered.loc[entered.pnl.notna(),"signal"]+LAT).all()
    assert f.loc[~f.trade,"pnl"].eq(0).all()
    assert not f.duplicated(["event_id","radius","arm"]).any()
    assert (f.groupby(["event_id","radius"]).arm.nunique()==15).all()
    detail=[]
    for (split,radius,arm),g in f.groupby(["split","radius","arm"]):
        skipped=g[~g.trade]
        chosen=g[g.trade]
        common=chosen[chosen.baseline.notna()&chosen.pnl.notna()]
        detail.append(dict(split=split,radius=radius,arm=arm,skipped=len(skipped),
            skipped_profits=skipped.loc[skipped.baseline>0,"baseline"].sum(),
            skipped_losses=skipped.loc[skipped.baseline<0,"baseline"].sum(),
            skipped_unknown=skipped.baseline.isna().sum(),matched=len(common),first_cash=common.baseline.sum(),
            delayed_cash=common.pnl.sum(),improved=(common.pnl>common.baseline+1e-7).sum(),
            worsened=(common.pnl<common.baseline-1e-7).sum()))
    pd.DataFrame(detail).to_csv(OUT/"delayed_attribution.csv",index=False)


def run():
    f=pd.read_parquet(OUT/"management_paths.parquet").query("radius in [2,4]")
    e=pd.read_parquet(OUT/"events.parquet",columns=["event_id","center","deadline_ns"])
    f=f.merge(e,on="event_id",validate="many_to_one")
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for block in pool.map(day_routes,(g for _,g in f.groupby("day"))):
            rows.extend(block)
    result=pd.DataFrame(rows)
    result.to_parquet(OUT/"delayed_entries.parquet",index=False)
    summarize(result)
    audit_decisions(result)


if __name__=="__main__":
    run()
