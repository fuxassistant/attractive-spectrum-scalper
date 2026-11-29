"""Allocate one actual GC position to a causal shadow strategy using only fully settled days."""
import argparse
from datetime import datetime
from hashlib import blake2b
import json

import numpy as np
import pandas as pd
from numba import njit

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run as get_trace
from .coverage import bounds


PLAYERS=("seed31_oneway0.225","seed73_oneway0.225","correctday_seed31_oneway0.225","delayedfeed_seed31_oneway0.225")


def signals(due):
    streams=[]
    foreign=RESULT/"external_release_delay.parquet"
    for key in PLAYERS:
        delayed=key.startswith("delayedfeed_")
        tag="strict_publication_management"
        get_trace(31,.225,due,tag=tag,source_key=key,flat_first=True,account_mode="daily_clock",
                  foreign_file=None if delayed else foreign,trace_arm="fixed_0225")
        f=pd.read_parquet(DEST/key/(tag+"_trace.parquet"))
        streams.append(f)
    baseline=streams[0]
    for f in streams[1:]:
        assert f[["available_ms","fill_bid","fill_ask"]].equals(baseline[["available_ms","fill_bid","fill_ask"]])
    shadow=pd.concat([f.groupby("day").parent_day_cash.first().rename(k) for f,k in zip(streams,PLAYERS)],axis=1)
    shadow.index=pd.to_datetime(shadow.index)
    shadow["WAIT"]=0.
    return baseline,shadow,np.stack([f.position.to_numpy(np.int8) for f in streams]+[np.zeros(len(baseline),np.int8)])


def select_day(history,objective):
    completed=history.dropna()
    if len(completed)<15:
        return "WAIT"
    if objective=="daily":
        values=completed.median()
    else:
        groups=history.groupby(history.index.to_period("W"))
        week=groups.sum().where(groups.count().eq(groups.size(),axis=0)).dropna()
        if len(week)<4:
            return "WAIT"
        values=week.median()
    return values.idxmax() if values.max()>0. else "WAIT"


@njit
def account(actions,bid,ask,day_index,first_spell,last_spell):
    count=len(first_spell)
    net=np.zeros(count)
    opens=np.zeros(count,np.int64)
    qty=np.zeros(count,np.int64)
    held=np.zeros(count,np.int8)
    pos=0
    cash=previous=0.
    for i in range(len(bid)):
        d=day_index[i]
        first=i==0 or d!=day_index[i-1]
        if first and first_spell[d]:
            cash=previous=0.
            pos=0
        target=actions[i]
        if abs(target-pos)==2:
            target=0
        change=target-pos
        if change!=0:
            cash-=change*(ask[i] if change>0 else bid[i])
            qty[d]+=abs(change)
            opens[d]+=int(target!=0)
            pos=target
        if i==len(bid)-1 or d!=day_index[i+1]:
            liquidation=cash+pos*(bid[i] if pos>0 else ask[i])
            net[d]=liquidation-previous
            if last_spell[d] and pos!=0:
                net[d]=np.nan
            previous=liquidation
            held[d]=pos
    return net,opens,qty,held


def run(due):
    market,shadow,actions=signals(due)
    folder=DEST/"strategy_allocation"
    folder.mkdir(exist_ok=True)
    dates=shadow.index
    n=len(dates)
    times=pd.to_datetime(market.day)
    dayidx=dates.searchsorted(times)
    src=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    expected=pd.DatetimeIndex(src.loc[src.model=="enriched_adaptive","day"].unique()).sort_values()
    expected=expected[(expected>=dates[0])&(expected<=dates[-1])]
    ids=expected.searchsorted(dates)
    assert expected[ids].equals(dates)
    first=np.r_[True,np.diff(ids)>1]
    last=np.r_[first[1:],True]
    bid=market.fill_bid.to_numpy()
    ask=market.fill_ask.to_numpy()
    keys=[*PLAYERS,"WAIT"]
    menus={k:[k]*n for k in keys}
    choices=[]
    initial=pd.Timestamp("2026-04-01")
    for tag,horizon,objective in (("daily_40",56,"daily"),("weekly_8",56,"weekly"),
                                  ("initial_only",84,"weekly")):
        selected=[]
        for date in dates:
            cut=date if tag=="daily_40" else date.to_period("W").start_time
            if tag=="initial_only":
                cut=min(cut,initial)
            eligible=expected[(expected<cut)&(expected>=cut-pd.Timedelta(days=horizon))]
            h=shadow.reindex(eligible)
            # All shadows settle at their last archived M3 on an earlier date.
            assert not len(h) or h.index.max()<date
            pick=select_day(h,objective)
            selected.append(pick)
            choices.append(dict(day=date,rule=tag,choice=pick,cut=cut,eligible_days=len(h),
                                known_all_days=len(h.dropna()),latest=h.dropna().index.max() if len(h.dropna()) else None))
        menus[tag]=selected
    # Causal control broadcasts a deterministic random strategy before the date opens.
    for seed in range(100):
        menus[f"random_{seed}"]=[PLAYERS[int.from_bytes(blake2b(f"{date.date()}/{seed}".encode(),
            digest_size=8).digest(),"big")%len(PLAYERS)] for date in dates]
    daily=[]
    for label,selected in menus.items():
        code=np.array([keys.index(k) for k in selected])
        chosen=actions[code[dayidx],np.arange(len(dayidx))]
        cash,opens,turn,overnight=account(chosen,bid,ask,dayidx,first,last)
        daily.append(pd.DataFrame(dict(day=dates,rule=label,choice=selected,net=cash,opens=opens,turn=turn,
            end_position=overnight,spell_start=first,spell_end=last)))
    actual=pd.concat(daily,ignore_index=True)
    actual.to_parquet(folder/"daily.parquet",index=False)
    pd.DataFrame(choices).to_csv(folder/"choices.csv",index=False)
    summary=[]
    matched=[]
    for period,a,b in (("all","2025-10-01","2026-09-10"),("cal","2026-04-01","2026-05-31"),
                       ("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
        cal=expected[(expected>=a)&(expected<=b)]
        used=actual[actual.day.between(a,b)]
        table=used.pivot(index="day",columns="rule",values="net").reindex(cal)
        candidates=table[[*PLAYERS,"daily_40","weekly_8","initial_only","WAIT"]]
        common=candidates.notna().all(1)
        for arm,g in used.groupby("rule"):
            valid=table[arm]
            weeks=valid.groupby(valid.index.to_period("W"))
            w=weeks.sum().where(weeks.size()==weeks.count())
            lo,hi=bounds(w.to_numpy())
            summary.append(dict(period=period,rule=arm,calendar_days=len(cal),known_days=valid.count(),
                known_cash=valid.sum(min_count=1),green_days=(valid>0).sum(),median_day=valid.median(),
                two=((g.opens>=2)&g.net.notna()).sum(),orders=g.opens.sum(),weeks=len(w),known_weeks=w.count(),
                weekly_median=w.dropna().median() if w.notna().any() else np.nan,lower=lo,upper=hi,
                green_weeks=(w>0).sum(),worst=valid.min(),open_spell_end=((g.end_position!=0)&g.spell_end).sum()))
            if arm in candidates:
                v=valid.where(common)
                grp=v.groupby(v.index.to_period("W"));wk=grp.sum().where(grp.size()==grp.count()).dropna()
                matched.append(dict(period=period,rule=arm,days=v.count(),sum=v.sum(min_count=1),
                    weeks=len(wk),median=wk.median() if len(wk) else np.nan,green=(wk>0).sum()))
    pd.DataFrame(summary).to_csv(folder/"scores.csv",index=False)
    pd.DataFrame(matched).to_csv(folder/"common.csv",index=False)
    print("one-ounce strict-clock allocation",len(shadow),len(market),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    run(datetime.fromisoformat(p.parse_args().until))
