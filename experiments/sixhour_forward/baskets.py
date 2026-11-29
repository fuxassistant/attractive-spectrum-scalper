"""Pre-contact averaging with one fixed structural stop and a conserved decision-time risk budget."""
import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.report import account
from .calendar_bounds import calculate
from .evaluate import totals,weeks
from .gc_scale import DEST
from .scaled_eval import data,period

MODES=("full","half","half_add_now","half_add_recoil","delay_recoil")


@njit
def find_adds(book,signal,side,base_price,risk,end):
    raw,t,b,a,seg=book
    fill=signal+LAT
    i=index_at(raw,t,seg,fill)
    exit_signal=end-LAT
    direct=recoil=-1
    low=0.
    for k in range(i,np.searchsorted(t,exit_signal,"left")):
        stamp=max(fill,t[k])
        if stamp>=exit_signal:break
        if seg[k]!=seg[i]:break
        loss_mark=side*((b[k] if side==1 else a[k])/10.-base_price)
        if direct<0 and loss_mark<=-.5*risk+1e-8:
            direct=stamp
            low=loss_mark
        if direct>=0:
            low=min(low,loss_mark)
            if stamp>direct and loss_mark-low>=risk/8.-1e-8:
                recoil=stamp
                break
    return direct,recoil


@njit
def evaluate(book,signal,side,risk,base_cash,end,mode,direct,recoil):
    raw,t,b,a,seg=book
    allocated=1. if mode==0 else (0. if mode==4 else .5)
    if not np.isfinite(base_cash):
        return np.nan,-1,allocated,np.nan,np.nan,np.nan,-1
    fill=signal+LAT
    first=index_at(raw,t,seg,fill)
    ex=index_at(raw,t,seg,end)
    if first<0 or ex<first:return np.nan,-1,allocated,np.nan,np.nan,np.nan,-1
    base=(a[first] if side==1 else b[first])/10.
    leave=(b[ex] if side==1 else a[ex])/10.
    floor=base-side*risk
    trig=direct if mode==2 else (recoil if mode>=3 else -1)
    added=0.;add_px=base;ai=-1
    if trig>=0:
        now=index_at(raw,t,seg,trig)
        ai=index_at(raw,t,seg,trig+LAT)
        if min(ai,now)<0 or seg[ai]!=seg[first] or seg[now]!=seg[first] or trig+LAT>end:
            return np.nan,-1,allocated,np.nan,np.nan,np.nan,-1
        executable=(a[now] if side==1 else b[now])/10.
        distance=side*(executable-floor)
        if distance>0:
            available=(1-allocated)*risk
            added=min(2. if mode==4 else 1.,available/distance)
            add_px=(a[ai] if side==1 else b[ai])/10.
    cash=allocated*base_cash+added*side*(leave-add_px)
    budget_used=allocated*risk+added*side*(add_px-floor)
    low=0.
    for k in range(first,ex+1):
        mark=(b[k] if side==1 else a[k])/10.
        pnl=allocated*side*(mark-base)
        if ai>=0 and k>=ai:pnl+=added*side*(mark-add_px)
        low=min(low,pnl)
    return cash,end,allocated,added,budget_used/risk,-min(low,cash),trig


def run():
    root=DEST/"baskets";root.mkdir(exist_ok=True)
    f=pd.read_parquet(DEST/"scores.parquet").query("bank=='clock' and available_vol>0")
    _,orders,slots=data()
    o=orders[orders.policy_stop=="units4"]
    x=f.merge(o,on=["id","scale"],validate="one_to_one")
    output=[]
    for day,g in x.groupby("day"):
        book=tape(day)
        raw,t,b,a,seg=book
        for r in g.itertuples():
            first=index_at(raw,t,seg,r.signal+LAT)
            risk=4*r.unit
            if r.end>=0 and first>=0:
                base=(a[first] if r.side==1 else b[first])/10.
                direct,recoil=find_adds(book,r.signal,r.side,base,risk,r.end)
            else:direct=recoil=-1
            for mode,name in enumerate(MODES):
                res=evaluate(book,r.signal,r.side,risk,r.pnl,r.end,mode,direct,recoil)
                cash,exit_ns,first_size,extra,budget,mae,at=res
                output.append(dict(id=r.id,day=day,scale=r.scale,mode=name,pnl=cash,end=exit_ns,base_size=first_size,
                                   add_size=extra,budget_used=budget,mae=mae,add_trigger=at))
    f_out=pd.DataFrame(output)
    original=x.set_index(["id","scale"]).sort_index()
    new=f_out[f_out["mode"]=="full"].set_index(["id","scale"]).sort_index()
    assert original.index.equals(new.index)
    np.testing.assert_allclose(original.pnl,new.pnl,equal_nan=True,atol=1e-8,rtol=0)
    np.testing.assert_allclose(original.end,new.end,atol=0,rtol=0)
    f_out.to_parquet(root/"episodes.parquet",index=False,compression="zstd")
    full=f.drop(columns=["day"]).merge(f_out,on=["id","scale"],validate="one_to_many")
    dates=np.array(sorted(slots.day.unique()))
    stats=[];days=[];weekrows=[]
    for (era,scale,mode),g in full.groupby(["period","scale","mode"]):
        for plan in ("all","wide","strict"):
            candidates=g[g[plan]]
            led=account(candidates)
            d=daily_results(led,dates[period(dates)==era]);w=weeks(d)
            tag=dict(period=era,scale=scale,mode=mode,plan=plan)
            extra=led.add_size.gt(0)
            known=led.pnl.notna()
            filled=led.base_size.gt(0)|extra
            entries=led[known&filled].groupby("day").size().reindex(d.index,fill_value=0)
            stats.append(dict(**tag,completed_filled=int((known&filled).sum()),pending_unfilled_zero=int((known&~filled).sum()),
                              filled_days=entries.gt(0).sum(),filled_day_median=entries.median(),
                              with_additional_leg=int((led.base_size.gt(0)&extra).sum()),new_leg_count=extra.sum(),
                              positive_after_adds=led.loc[extra,"pnl"].gt(0).sum(),
                              mean_added_size=led.loc[extra,"add_size"].mean(),initial_budget_exceeded=led.budget_used.gt(1+1e-8).sum(),
                              max_budget_fraction=led.budget_used.max(),cash_exceeded_budget=led.pnl.lt(-4*led.unit-1e-8).sum(),
                              max_mtm_loss=led.mae.max(),**totals(d,w,led)))
            days.append(d.reset_index().assign(**tag));weekrows.append(w.reset_index().assign(**tag))
    pd.DataFrame(stats).to_csv(root/"accounts.csv",index=False)
    pd.concat(days).to_csv(root/"daily.csv",index=False);pd.concat(weekrows).to_csv(root/"weekly.csv",index=False)
    calculate(root,["period","scale","mode","plan"])


if __name__=="__main__":run()
