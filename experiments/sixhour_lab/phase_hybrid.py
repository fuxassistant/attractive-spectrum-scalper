"""A single GC position shared by the GRU and a first-touch phase strategy."""
import json
from itertools import product
import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .coverage import bounds
from .phase_range_minutes import SAVE
from experiments.brick_risk_player.build import tape
from experiments.sixhour_flow.poc import execute
from experiments.session_poi_profile.build import boundaries


SOURCE=RESULT.parents[1]/"sixhour_flow/canonical"
ACTORS=("seed31_oneway0.225","delayedfeed_seed31_oneway0.225")


def phase_offers():
    cache=SAVE/"hybrid_phase_offers_v2.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    records=[]
    for file in sorted((SOURCE/"quarter_check/days").glob("*.parquet")):
        day=file.stem
        if not "2026-04-01"<=day<="2026-09-10":
            continue
        raw=pd.read_parquet(file)
        if raw.empty:
            continue
        raw=raw[(raw.source=="sampled") & (raw.kind=="edge")].sort_values(["decision_ns","uid"])
        if raw.empty:
            continue
        anchors=pd.read_parquet(SOURCE/"first_waves"/file.name).set_index("uid")
        book=tape(day)
        lock=-1
        for r in raw.itertuples():
            if r.decision_ns<=lock:
                continue
            lock=r.release # Published phase end plus the same 350ms buffer for every offer, regardless of outcomes.
            if r.phase=="Overlap":
                continue
            center=anchors.loc[r.uid,"center"]
            side=r.toward*(1 if r.phase=="NY" else -1)
            row=dict(date=day,phase=r.phase,signal_ns=r.decision_ns,ticket="phase",direction=side,uid=r.uid)
            for label,dr in (("normal",side),("opposite",-side)):
                pnl,exit_at,_=execute(*book,int(r.decision_ns),int(dr),int(r.release-350_000_000),
                                      center,r.width,r.width,False,100_000_000)
                lookup="phase_end_real_"+("pass" if dr==r.toward else "reflect")+"_100"
                assert np.isclose(pnl,getattr(r,lookup),equal_nan=True)
                row[label]=pnl
                row[label+"_end"]=int(exit_at)
            records.append(row)
    f=pd.DataFrame(records)
    f.to_parquet(cache,index=False)
    return f


def books(parent,local):
    g=pd.read_parquet(DEST/parent/"playbook_cases.parquet")
    g=g[g.day.between("2026-04-01","2026-09-10")].copy()
    g["signal_ns"]=g.signal*1_000_000
    g["end_ns"]=pd.array(np.where(g.mature.notna(),g.mature*1_000_000,-1),dtype="int64")
    g["ticket"]="gru"
    for day,rows in g.groupby("day"):
        clocks=boundaries(day)
        idx=np.searchsorted(clocks,rows.signal_ns.to_numpy(),side="right")-1
        g.loc[rows.index,"phase"]=np.clip(idx,0,4)
    g["phase"]=g.phase.map(dict(enumerate(["Asia","London","Overlap","NY","after_NY"])))
    assert g.phase.notna().all()
    g["net"]=g.parent
    g=g.rename(columns={"day":"date"})
    fields=["date","signal_ns","direction","end_ns","net","phase","ticket"]
    pg=g[fields]
    offers=[]
    for tag in ("normal","opposite"):
        ph=local.rename(columns={tag:"net",tag+"_end":"end_ns"}).copy()
        if tag=="opposite":
            ph["direction"]*=-1
        offers.append(pd.concat([pg,ph[fields]],ignore_index=True).sort_values(["signal_ns","ticket"]))
    return offers


def portfolio(events,dates,policy):
    rows=[]
    accepted=[]
    for date in dates:
        g=events[events.date==date]
        busy=-1
        money=0.
        opens=phase_n=skipped=0
        for r in g.itertuples():
            local=r.ticket=="phase"
            if policy=="gru_only" and local or policy=="phase_only" and not local:
                continue
            if policy=="assigned_phase" and not local and r.phase!="Overlap":
                continue
            if r.signal_ns<=busy:
                skipped+=1
                continue
            assert r.end_ns<0 or r.end_ns>r.signal_ns
            accepted.append(dict(date=date,signal_ns=r.signal_ns,close_ns=r.end_ns,ticket=r.ticket,
                                 phase=r.phase,side=r.direction,net=r.net,policy=policy))
            opens+=1
            phase_n+=int(local)
            if r.end_ns<0 or not np.isfinite(r.net):
                money=np.nan
                break
            money+=r.net
            busy=r.end_ns
        rows.append(dict(date=date,policy=policy,money=money,opens=opens,phase_opens=phase_n,skipped_busy=skipped))
    return pd.DataFrame(rows),pd.DataFrame(accepted)


def run():
    local=phase_offers()
    calendar=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    expected=pd.DatetimeIndex(calendar.loc[calendar.model=="enriched_adaptive","day"].unique()).sort_values()
    all_days=[]
    all_trades=[]
    stats=[]
    for parent in ACTORS:
        known=pd.read_csv(DEST/parent/"native_management_days.csv",parse_dates=["day"])
        known=known[known.arm=="fixed_0225"].set_index("day").sort_index()
        local_calendar=[p.stem for p in (SOURCE/"quarter_check/days").glob("*.parquet")]
        dates=sorted(set(known.index.strftime("%Y-%m-%d"))&set(local_calendar))
        dates=[d for d in dates if "2026-04-01"<=d<="2026-09-10"]
        for mode,log in zip(("normal","opposite"),books(parent,local)):
            policies=("gru_only","phase_only","first_free","assigned_phase") if mode=="normal" else ("first_free","assigned_phase")
            for policy in policies:
                d,paid=portfolio(log,dates,policy)
                d["mode"]=mode
                d["parent"]=parent
                d["scenario"]=policy+"_"+mode
                if policy=="gru_only":
                    assert np.allclose(d.money,known.reindex(pd.to_datetime(d.date)).net,equal_nan=True)
                all_days.append(d)
                all_trades.append(paid.assign(mode=mode,parent=parent))
        history=pd.concat([x for x in all_days if x.parent.iat[0]==parent],ignore_index=True)
        history["date"]=pd.to_datetime(history.date)
        periods=(("all","2026-04-01","2026-09-10"),("spring","2026-04-01","2026-05-31"),
                 ("summer","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10"))
        calendars=(("actor_source",expected),("session_weekdays",expected[expected.weekday<5]))
        for (label,calendar),(period,left,right) in product(calendars,periods):
            dates=calendar[(calendar>=left)&(calendar<=right)]
            panel=history.pivot(index="date",columns="scenario",values="money").reindex(dates)
            common=panel.notna().all(1)
            weeks=dates.to_period("W")
            for policy in panel:
                base=history[history.scenario==policy].set_index("date").reindex(dates)
                pay=base.money.where(common)
                w=pay.groupby(weeks).sum().where(pay.groupby(weeks).count()==pay.groupby(weeks).size())
                lo,hi=bounds(w)
                stats.append(dict(parent=parent,calendar=label,period=period,policy=policy,expected_dates=len(dates),common_days=common.sum(),
                       net=pay.sum(),median_day=pay.median(),green_days=(pay>0).sum(),orders=base.opens[common].sum(),
                       phase_orders=base.phase_opens[common].sum(),at_least_two=(base.opens[common]>=2).sum(),
                       calendar_weeks=len(w),known_weeks=w.count(),median_week=w.median(),low=lo,high=hi,
                       worst=pay.min(),without_best3=pay.sum()-pay.nlargest(3).sum(),skips=base.skipped_busy[common].sum()))
    pd.concat(all_days).to_parquet(SAVE/"hybrid_days.parquet",index=False)
    pd.concat(all_trades).to_parquet(SAVE/"hybrid_selected.parquet",index=False)
    pd.DataFrame(stats).to_csv(SAVE/"hybrid_scores.csv",index=False)


if __name__=="__main__":
    run()
