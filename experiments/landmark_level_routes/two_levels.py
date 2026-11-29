"""Exploratory replay from a watched level to a second level published before the watch."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.small_take_player.inputs import HISTORY,is_sep
from .build import OUT, MIN, all_days, read_all, source_levels, week_of
from .calendar import market_clocks
from .paths import LAT, NS, index_at, fill_trade
from experiments.landmark_regimes.events import week_interval


def make_leg(day):
    quotes=tape(day)
    clocks=market_clocks(day)
    sym="GCZ6" if is_sep(day) else HISTORY[day]["symbol"]
    midnight=pd.Timestamp(day,tz="UTC").value
    marks=[]
    for (start,name),(end,via) in zip(clocks,clocks[1:]):
        if start+5*MIN>=end:
            continue
        levels=source_levels(quotes,start+5*MIN,end,midnight)
        for kind,price in levels.items():
            marks.append(dict(day=day,symbol=sym,bank="leg",source=name+"→"+via,kind=kind,bin=price,published=end,
                              observed_end=end))
    pd.DataFrame(marks).to_parquet(OUT/"legs"/(day+".parquet"),index=False)


def prepare_jobs(weekly_walls=False, earlier_only=False):
    f=read_all("grid").sort_values(["now","bin"]).reset_index(drop=True)
    f["rid"]=f.index
    f["period"]=np.select([f.day<"2026-07-01",f.day<"2026-08-01"],["train","july"],default="test")
    if earlier_only:
        f=f[f.period=="train"]
    births=pd.concat([read_all("births"),read_all("legs")],ignore_index=True)
    jobs=[]
    for day,frame in f.groupby("day"):
        old=(pd.Timestamp(week_of(day))-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        history=births[births.day.between(old,day)&births.symbol.eq(frame.symbol.iat[0])]
        records=[]
        for now,group in frame.groupby("now"):
            available=history[history.published<=now]
            for bank,pool in available.groupby("bank"):
                if weekly_walls and bank!="clock":
                    continue
                prices=pool.sort_values("published").drop_duplicates("bin",keep="last").set_index("bin")
                targets=prices[["source","kind","published"]].to_dict("index")
                walls={bank:set(prices.index)}
                if weekly_walls:
                    monday=week_of(day)
                    prior=set(pool.loc[pool.day<monday,"bin"])
                    current=set(pool.loc[pool.day>=monday,"bin"])
                    walls={"matched_clock":prior|current,"prior_only":prior-current,"both_weeks":prior&current}
                base=group[group.distance.between(3,10)].copy()
                base["near"]=(base.distance-6).abs()
                base["tie"]=(base.bin.astype("int64")*2654435761+(now//10**9)*1103515245)%2147483647
                for label,eligible_bins in walls.items():
                    eligible=base[base.bin.isin(eligible_bins)]
                    if eligible.empty:
                        continue
                    r=eligible.sort_values(["near","tie","bin"]).iloc[0]
                    probes=[(label,r)]
                    if weekly_walls:
                        neutral=group[(group.side==r.side)&~group.bin.isin(prices.index)&((group.bin-r.bin).abs()<=2)].copy()
                        if not neutral.empty:
                            neutral["offset"]=(neutral.bin-r.bin).abs()
                            neutral["tie"]=(neutral.bin.astype("int64")*2654435761+(now//10**9)*1103515245)%2147483647
                            probes.append((label+"_neighbor",neutral.sort_values(["offset","tie"]).iloc[0]))
                    for candidate,sel in probes:
                        record={k:sel[k] for k in ("rid","day","period","clock","next_clock","now","deadline","bin","distance",
                                                   "side","touch","touch_ns","accepted","retest","retest_ns","complete")}
                        original=targets.get(sel.bin,{"source":"ordinary","kind":"ordinary","published":now})
                        records.append((dict(record,bank=candidate,source=original["source"],kind=original["kind"],
                                             source_ns=original["published"]),targets))
        jobs.append((day,records))
    return jobs


def simulate(job):
    day,requests=job
    data=tape(day)
    raw,t,b,a,seg=data
    orders=[]
    for r,targets in requests:
        for rule in ("touch","role"):
            state=r["touch"] if rule=="touch" else r["retest"]
            signal=int(r["touch_ns"] if rule=="touch" else r["retest_ns"])
            direction=int(-r["side"] if rule=="touch" else r["side"])
            unknown=(r["complete"]==0 and r["touch"]!=-2 and state==-1)
            status=-1 if unknown else 0
            trial=dict(r,rule=rule,signal=signal,trade_side=direction,target_bin=np.nan,target_source="",target_ns=-1)
            for strat in ("route","mirror","fixed","fixed_mirror"):
                trial.update({strat+"_cash":np.nan,strat+"_status":status,strat+"_end":-1})
            orders.append(trial)
            if signal<0:
                continue
            i=index_at(raw,t,seg,signal)
            if i<0:
                for strat in ("route","mirror","fixed","fixed_mirror"):
                    trial[strat+"_status"]=-1
                continue
            mid=int(b[i]+a[i])/20
            pool=[p for p in targets if p!=r["bin"] and 3<=direction*(p*.5-mid)<=8]
            if not pool:
                continue
            target=min(pool,key=lambda p:(abs(direction*(p*.5-mid)-6),-targets[p]["published"],p))
            holder=targets[target]
            trial.update(target_bin=target,target_source=holder["source"],target_kind=holder["kind"],target_ns=holder["published"])
            goal=target*.5-direction*.5
            stop=r["bin"]*.5-direction*2
            deadline=min(signal+15*MIN,int(r["deadline"]))
            for strat in ("route","mirror","fixed","fixed_mirror"):
                side=direction if strat in ("route","fixed") else -direction
                if strat.startswith("fixed"):
                    pnl,end,code=fill_trade(*data,signal,side,20,20,deadline)
                else:
                    dest=goal if strat=="route" else 2*mid-goal
                    barrier=stop if strat=="route" else 2*mid-stop
                    pnl,end,code=trade_to_area(data,signal,side,dest,barrier,deadline)
                trial[strat+"_cash"],trial[strat+"_status"],trial[strat+"_end"]=pnl,code,end
    return pd.DataFrame(orders)


def trade_to_area(data,signal,side,target,stop,deadline):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,signal+LAT)
    if i<0:
        return np.nan,-1,-1
    paid=(a[i] if side>0 else b[i])
    # All barriers live on the $0.05 midpoint grid. Compare in half-ticks
    # so mirroring a decimal price cannot move a trigger by a whole book update.
    stop_ticks=round(stop*20)/2.
    take_ticks=round(target*20)/2.
    loss=side*(paid-stop_ticks)
    return fill_trade(*data,signal,side,0,loss,deadline,take_ticks)


def summarize(trials,destination="two_level_accounts.csv"):
    results=[]
    from .build import all_days
    dates=all_days()
    for (period,bank,rule),g in trials.groupby(["period","bank","rule"]):
        days=[d for d in dates if ("train" if d<"2026-07-01" else "july" if d<"2026-08-01" else "test")==period]
        for strat in ("route","mirror","fixed","fixed_mirror"):
            vals=g[strat+"_cash"]
            status=g[strat+"_status"]
            daily=pd.DataFrame({"day":g.day,"cash":vals,"unknown":status.lt(0)}).groupby("day").agg(
                cash=("cash","sum"),unknown=("unknown","sum")).reindex(days,fill_value=0)
            full=daily.loc[daily.unknown==0,"cash"]
            lo,hi=week_interval(full,full.index)
            results.append(dict(period=period,bank=bank,rule=rule,exit=strat,watches=len(g),trades=vals.count(),
                                unknown=status.lt(0).sum(),net_known=vals.sum(),full_days=len(full),full_net=full.sum(),
                                daily_lo=lo,daily_hi=hi,without_two_trades=vals.sum()-vals.nlargest(2).sum(),
                                without_two_days=full.sum()-full.nlargest(2).sum(),win=(vals.dropna()>0).mean()))
    pd.DataFrame(results).to_csv(OUT/destination,index=False)


def paired_walls(trials):
    # An unfilled watch expires with zero cash. Preserve uncertainty on sent orders.
    v=trials.copy()
    v["pnl"]=v.route_cash.where(v.signal.ge(0)&v.route_status.ne(0),0.)
    rows=[]
    for bank in ("matched_clock","prior_only","both_weeks"):
        base=v[v.bank.eq(bank)]
        neutral=v[v.bank.eq(bank+"_neighbor")]
        keys=["period","now","day","rule"]
        pairs=base.merge(neutral,on=keys,validate="one_to_one",suffixes=("","_neighbor"))
        for (part,rule),g in pairs.groupby(["period","rule"]):
            s=g.dropna(subset=["pnl","pnl_neighbor"])
            diff=s.pnl-s.pnl_neighbor
            lo,hi=week_interval(diff,s.day)
            rows.append(dict(period=part,bank=bank,rule=rule,watches=len(g),known=len(s),days=s.day.nunique(),
                             fills=s.route_cash.count(),neighbor_fills=s.route_cash_neighbor.count(),
                             distance=s.distance.mean(),neighbor_distance=s.distance_neighbor.mean(),net=s.pnl.sum(),
                             neighbor_net=s.pnl_neighbor.sum(),delta=diff.sum(),per_watch=diff.mean(),
                             week_lo=lo,week_hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"paired_walls.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["levels","trade","weekly_walls","earlier_walls"])
    args=p.parse_args()
    if args.stage=="levels":
        (OUT/"legs").mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(make_leg,all_days()))
    else:
        weekly=args.stage in ("weekly_walls","earlier_walls")
        supplement=args.stage=="earlier_walls"
        jobs=prepare_jobs(weekly,supplement)
        with ProcessPoolExecutor(3) as pool:
            df=pd.concat(list(pool.map(simulate,jobs)),ignore_index=True)
        prefix="weekly_walls" if weekly else "two_level"
        if supplement:
            later=pd.read_parquet(OUT/"weekly_walls_ledger.parquet",filters=[("period","!=","train")])
            assert set(later.period)=={"july","test"} and df.period.eq("train").all()
            df=pd.concat([df,later],ignore_index=True)
        assert not df.duplicated(["now","bank","rule"]).any()
        df.to_parquet(OUT/(prefix+"_ledger.parquet"),index=False,compression="zstd")
        summarize(df,prefix+"_accounts.csv")
        if weekly:
            paired_walls(df)
