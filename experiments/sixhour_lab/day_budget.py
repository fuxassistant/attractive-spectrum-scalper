"""First-passage daily account stops with a live liquidation mark."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,LAT
from experiments.poi_reversal_cost.build import OUT as OLD
from .weekly import OUT,scores


@njit
def simulate(data,stamps,sides,centers,deadlines,budget,peak_stop,leg_cap):
    raw,t,b,a,seg=data
    net=0.;high=0.;draw=0.;min_equity=0.;n=0;free=-1;halt=False;known=True;overshoot=0.
    for e in range(len(stamps)):
        clock=stamps[e]
        if halt or clock<free: continue
        side=sides[e];center=centers[e];deadline=deadlines[e]
        i=index_at(raw,t,seg,clock);j=index_at(raw,t,seg,clock+LAT)
        n+=1
        if min(i,j)<0 or seg[i]!=seg[j]:
            known=False;break
        entry=(a[j] if side>0 else b[j])/10.
        opening_mark=net+side*((b[j] if side>0 else a[j])/10.-entry)
        high=max(high,opening_mark);draw=max(draw,high-opening_mark);min_equity=min(min_equity,opening_mark)
        if (high if peak_stop else 0.)-opening_mark>=budget-1e-8:halt=True
        trigger=deadline
        # The parent registers a midpoint contact during entry transit; liquidation
        # becomes possible once the entry arrives.
        for k in range(i,np.searchsorted(t,deadline,"left")):
            if halt:
                trigger=clock+LAT;break
            if seg[k]!=seg[j]:known=False;break
            now=max(clock+LAT,t[k])
            if k>=j:
                g=side*((b[k] if side>0 else a[k])/10.-entry)
                mark=net+g
                high=max(high,mark);draw=max(draw,high-mark);min_equity=min(min_equity,mark)
                reference=high if peak_stop else 0.
                if reference-mark>=budget-1e-8:
                    halt=True;trigger=now;break
                if -g>=leg_cap-1e-8:
                    trigger=now;break
            if abs((a[k]+b[k])/20.-center)<=.5+1e-8:
                trigger=now;break
        if not known:break
        free=trigger+LAT
        at=index_at(raw,t,seg,free)
        if at<j or seg[j]!=seg[at]:known=False;break
        # Track all marks while the close travels to the market. The original
        # exit request is never duplicated if the daily limit is crossed here.
        begin=max(j,np.searchsorted(t,trigger,"left"))
        for k in range(begin,at+1):
            g=side*((b[k] if side>0 else a[k])/10.-entry)
            mark=net+g
            high=max(high,mark);draw=max(draw,high-mark);min_equity=min(min_equity,mark)
            ref=high if peak_stop else 0.
            if ref-mark>=budget-1e-8:halt=True
        net+=side*((b[at] if side>0 else a[at])/10.-entry)
        high=max(high,net);draw=max(draw,high-net);min_equity=min(min_equity,net)
        if halt:
            overshoot=max(0.,(high if peak_stop else 0.)-net-budget)
    return (net if known else np.nan),n,high,draw,min_equity,halt,overshoot


def universe(all_candidates=False):
    cols=["id","day","signal","side"]
    old=pd.read_parquet(OLD/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")[cols]
    poi=pd.read_parquet(OUT.parent/"poi_return_trend/events.parquet",columns=["event_id","center","deadline_ns"])
    p=pd.read_parquet(OLD/"predictions.parquet").query("model=='geometry'")[["id","prob","split"]]
    ref=p[p.split=="train"].prob.quantile(.25)
    hist=old.merge(p,on="id",validate="one_to_one").merge(poi,left_on="id",right_on="event_id",validate="one_to_one")
    fwd=OUT.parent/"sixhour_forward/inputs"
    new=pd.read_parquet(fwd/"decisions.parquet").query("bank=='clock'")[cols+["center","deadline_ns"]]
    q=pd.read_parquet(fwd/"frozen_scores.parquet").rename(columns={"geometry":"prob"})
    new=new.merge(q[["id","prob"]],on="id",validate="one_to_one").assign(split="sep")
    days=sorted(set(pd.read_csv(OUT.parent/"session_poi_profile/sessions.csv").day)|
        {x["date"] for x in json.loads((fwd/"contract_census.json").read_text())})
    f=pd.concat([hist,new],ignore_index=True)
    f["admitted"]=f.prob>=ref
    chosen=f if all_candidates else f[f.admitted]
    return chosen.sort_values(["signal","id"]),days


def day(g,params):
    data=tape(g.day.iloc[0])
    inputs=tuple(g[k].to_numpy() for k in ("signal","side","center","deadline_ns"))
    out=[]
    for tag,budget,peak,cap in params:
        if not np.isfinite(budget) and tag not in ("clock","per_trade4"):
            values=(0.,0,0.,0.,0.,False,0.)
        else:
            values=simulate(data,*inputs,budget,peak,cap)
        row=dict(zip(["net","orders","high","draw","lowest","halt","overshoot"],values))
        out.append(dict(day=g.day.iloc[0],policy=tag,budget=budget,**row))
    return out


def run():
    f,dates=universe()
    groups=list(f.groupby("day",sort=True))
    fixed=[("clock",np.inf,False,np.inf),("per_trade4",np.inf,False,4.)]
    with ThreadPoolExecutor(2) as pool:
        base=[r for block in pool.map(lambda v:day(v[1],fixed),groups) for r in block]
    frame=pd.DataFrame(base)
    foundation=frame[frame.policy=="clock"].set_index("day")
    shadow=foundation.draw.where(foundation.net.notna()).reindex(dates)
    # Observed days on which no signal was selected have a known zero account drawdown.
    shadow.loc[~shadow.index.isin(foundation.index)]=0.
    past=shadow.shift().rolling(20,min_periods=15)
    budgets=pd.DataFrame({"median":past.quantile(.5),"q75":past.quantile(.75)})
    def get(g):
        when,part=g
        params=[(q+"_"+mode,budgets.loc[when,q],mode=="peak",np.inf)
            for q in budgets for mode in ("opening","peak")]
        return day(part,params)
    with ThreadPoolExecutor(2) as pool:
        extra=[r for block in pool.map(get,groups) for r in block]
    result=pd.concat([frame,pd.DataFrame(extra)])
    stats=[];all_days=[]
    for policy,g in result.groupby("policy"):
        g=g.set_index("day").reindex(dates)
        standby=~g.index.isin(result.loc[result.policy==policy,"day"])
        for col in ("orders","net","high","draw","lowest","halt","overshoot"):
            g.loc[standby,col]=0
        g.index=pd.to_datetime(g.index)
        all_days.append(g.reset_index().assign(policy=policy))
        for label,a,b in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-30")):
            part=g.loc[a:b]
            stats.append(dict(policy=policy,split=label,halt_days=part.halt.sum(),
                peak_to_trough=part.draw.max(),worst_floating=part.lowest.min(),median_budget=part.budget.median(),
                worst_exit_slip=part.overshoot.max(),**scores(part.net,part.orders)))
    pd.concat(all_days).to_csv(OUT/"budget_daily.csv",index=False)
    pd.DataFrame(stats).to_csv(OUT/"budget_scores.csv",index=False)


if __name__=="__main__":run()
