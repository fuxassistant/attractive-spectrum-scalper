"""Compare price shocks on matched release clocks and equity changes on the same dates."""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .dataset import OUT
from .evaluate import select_account,weekly_view
from .macro_compute import calendar,trade_inputs,RULES
from .macro_schedule import SCHEDULES,DISCOVERY
from .robust_summary import adjacent_bootstrap


def marks():
    q=pd.read_parquet(OUT/"macro_native_windows.parquet")
    fields=["midrange","max_spread","median_spread","max_100ms_exit_move","max_100ms_roundtrip_loss"]
    source=[]
    for (source_day,family,span,period),g in q[q.known].groupby(["source_day","family","span","period"]):
        real=g[g.schedule.eq("actual")]
        if not len(real):continue
        for pool,buffer in [("same_day",g[g.schedule.isin(["earlier60","later60","earlier120","later120"])]),
                            ("same_clock_week",g[g.schedule.isin(["previous7","next7","previous14","next14"])])]:
            if not len(buffer):continue
            for field in fields:
                actual=real[field].iat[0];control=buffer[field].median()
                source.append(dict(source_day=source_day,family=family,span=span,period=period,control=pool,
                                   available_controls=len(buffer),metric=field,actual=actual,placebo=control,
                                   difference=actual-control,ratio=(actual/control if control>1e-10 else np.nan)))
    pair=pd.DataFrame(source)
    pair.to_csv(OUT/"macro_market_paired_dates.csv",index=False)
    summary=[]
    for set_name,chosen in [("all",pair),("exclude_discovery",pair[~pair.source_day.isin(DISCOVERY)])]:
        for fam,h in [("both",chosen),*list(chosen.groupby("family"))]:
            for (span,period,control,metric),g in h.groupby(["span","period","control","metric"]):
                pos=(g.difference>1e-8).sum();neg=(g.difference< -1e-8).sum()
                summary.append(dict(set_name=set_name,family=fam,span=span,period=period,control=control,metric=metric,
                                    matched_dates=len(g),actual_median=g.actual.median(),placebo_median=g.placebo.median(),
                                    median_paired_diff=g.difference.median(),paired_larger=pos,paired_smaller=neg,
                                    paired_ratio_median=g.ratio.median(),
                                    sign_test_two_sided=binomtest(pos,pos+neg).pvalue if pos+neg else np.nan))
    pd.DataFrame(summary).to_csv(OUT/"macro_market_summary.csv",index=False)


def accounts(changes_file="macro_changes.parquet",rules=None,prefix="macro"):
    original=trade_inputs()
    changes=pd.read_parquet(OUT/changes_file)
    if rules is None:rules=[*RULES,"no_extension"]
    inv=pd.read_csv(OUT/"macro_control_inventory.csv")
    cal=calendar()
    folds=[];daily_records=[];action_changes=[];weekly_records=[]
    reference={}
    for system,frame in original.groupby("system"):
        base=frame.assign(pnlX=frame.base,endX=frame.base_end)
        old,old_days=select_account(base,cal.day,"X")
        reference[system]=old
        for set_name in ["all","exclude_discovery"]:
            for schedule in SCHEDULES:
                changed=changes[changes.system.eq(system)&changes.schedule.eq(schedule)&changes.set_name.eq(set_name)]
                for rule in rules:
                    c=changed[changed.rule.eq(rule)].set_index("id")
                    v=base.set_index("id").copy()
                    active=c[c.keep]
                    v.loc[active.index,"pnlX"]=active.payout
                    v.loc[active.index,"endX"]=active.finish
                    v=v.drop(index=c.index[~c.keep]).reset_index()
                    ledger,new_days=select_account(v,cal.day,"X")
                    key=dict(system=system,schedule=schedule,set_name=set_name,rule=rule)
                    daily=new_days[["cash","orders"]].rename(columns={"cash":"cash_new","orders":"orders_new"}).join(
                        old_days[["cash","orders"]].rename(columns={"cash":"cash_original","orders":"orders_original"}))
                    daily["gain"]=daily.cash_new-daily.cash_original
                    daily_records.append(daily.reset_index().assign(**key))
                    base_ids=set(old.id);new_ids=set(ledger.id)
                    cash_old=old.set_index("id").cash;cash_new=ledger.set_index("id").cash
                    shared=set(c.index)&base_ids&new_ids
                    for kind,ids in [("modified_shared",shared),("unlocked",new_ids-base_ids),("dropped",base_ids-new_ids)]:
                        for hit in ids:
                            action_changes.append(dict(**key,id=hit,day=hit[:10],kind=kind,
                                before=cash_old.get(hit,np.nan),after=cash_new.get(hit,np.nan)))
                    for split,dates in [("whole",cal.day),*[(x,h.day) for x,h in cal.groupby("split")]]:
                        d=daily.loc[dates]
                        day_pair=d.dropna(subset=["cash_new","cash_original"])
                        new_week=weekly_view(d.rename(columns={"cash_new":"cash","orders_new":"orders"})[["cash","orders"]])
                        old_week=weekly_view(d.rename(columns={"cash_original":"cash","orders_original":"orders"})[["cash","orders"]])
                        w=pd.concat([new_week.cash.rename("adjusted"),old_week.cash.rename("base")],axis=1)
                        w["full_calendar"]=new_week.full_calendar
                        strict=w[w.full_calendar].dropna()
                        wk=adjacent_bootstrap(strict[["adjusted","base"]].to_numpy(),strict.index.start_time)
                        still=set(ledger.loc[ledger.day.isin(dates),"id"]);was=set(old.loc[old.day.isin(dates),"id"])
                        modified=set(c[c.action.isin(["flatten_open","close_instead_of_extension"])].index)&still
                        drp=(set(c[c.action.eq("skip_signal")].index)&was)-still
                        folds.append(dict(**key,split=split,days=len(d),paired_known_dates=len(day_pair),
                            paired_base=day_pair.cash_original.sum(),paired_adjusted=day_pair.cash_new.sum(),gain=day_pair.gain.sum(),
                            calendar_net_new=d.cash_new.sum() if d.cash_new.notna().all() else np.nan,
                            settled_new=d.cash_new.count(),orders_new=len(still),orders_base=len(was),
                            new_slots=len(still-was),lost_slots=len(was-still),changed_exits=len(modified),
                            blocked_previously_open=len(drp),full_paired_weeks=len(strict),
                            median_week_new=strict.adjusted.median(),median_week_base=strict.base.median(),
                            positive_weeks_new=strict.adjusted.gt(1e-8).sum(),
                            lower_median_difference=wk.get("lo",np.nan),upper_median_difference=wk.get("hi",np.nan)))
                        if split!="whole":
                            weekly_records.append(w.rename_axis("week").reset_index().assign(**key,split=split))
    summary=pd.DataFrame(folds)
    summary.to_csv(OUT/(prefix+"_accounts.csv"),index=False)
    daily=pd.concat(daily_records,ignore_index=True)
    daily.to_parquet(OUT/(prefix+"_account_days.parquet"),index=False)
    pd.DataFrame(action_changes).to_csv(OUT/(prefix+"_account_order_changes.csv"),index=False)
    pd.concat(weekly_records,ignore_index=True).to_csv(OUT/(prefix+"_account_weeks.csv"),index=False)
    # Every planned marked day has at most one release per fixed overlay.
    dates=inv[inv.active_schedule][["source_day","day","schedule","family"]]
    if dates.duplicated(["day","schedule"]).any():raise ValueError("Overlapping sources require explicit attribution")
    effect=daily.merge(dates,on=["day","schedule"],validate="many_to_one")
    effect=effect[effect.set_name.eq("all")]
    effect.to_csv(OUT/(prefix+"_event_pnl.csv"),index=False)
    matched=[]
    for (source_day,system,rule),g in effect.groupby(["source_day","system","rule"]):
        actual=g[g.schedule.eq("actual")]
        if len(actual)!=1 or pd.isna(actual.gain.iat[0]):continue
        for ctrl,mask in [("same_day",g.schedule.isin(["earlier60","later60","earlier120","later120"])),
                          ("same_clock_week",g.schedule.isin(["previous7","next7","previous14","next14"]))]:
            z=g[mask].dropna(subset=["gain"])
            if len(z):matched.append(dict(source_day=source_day,system=system,rule=rule,control=ctrl,
                                          controls=len(z),actual=actual.gain.iat[0],placebo=z.gain.median()))
    pd.DataFrame(matched).to_csv(OUT/(prefix+"_event_pnl_pairs.csv"),index=False)


if __name__=="__main__":
    marks();accounts()
