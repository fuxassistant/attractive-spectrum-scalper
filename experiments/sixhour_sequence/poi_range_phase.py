"""Combine published phase market entries with reserving two-sided FIFO opportunities."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT,RES
from .evaluate import weekly_view


def play(events,dates,policy):
    accepted=[];daily=[]
    for day in dates:
        g=events[events.day.eq(day)].sort_values(["signal","kind","id"],kind="stable")
        busy=-1;money=0.;phase=filled=cycles=count=skips=0
        for r in g.itertuples():
            if policy!="first" and policy!=r.kind:
                continue
            if r.signal<=busy:
                skips+=1
                continue
            count+=1
            accepted.append(dict(policy=policy,day=day,signal=r.signal,end=r.end,id=r.id,kind=r.kind,
                cash=r.cash,entry=r.entry,status=r.status))
            if not np.isfinite(r.cash) or r.end<r.signal:
                money=np.nan
                break
            if r.kind=="phase":
                phase+=1
            else:
                filled+=int(r.entry>=0);cycles+=int(r.status==2)
            money+=r.cash;busy=r.end
        daily.append(dict(day=day,policy=policy,cash=money,reservations=count,phase=phase,
            pair_first=filled,pair_completed=cycles,occupied_skips=skips,real=filled+phase))
    return pd.DataFrame(accepted),pd.DataFrame(daily)


def run():
    directory=RES/"sixhour_lab/legacy/phase_range_transfer"
    source=pd.read_parquet(directory/"hybrid_phase_offers_v2.parquet")
    dates=pd.bdate_range("2026-04-01","2026-09-10").strftime("%Y-%m-%d")
    receipts=pd.read_parquet(OUT/"poi_range_fifo_all_account_days.parquet")
    receipts=receipts.query("stage=='touch' and horizon=='landmark' and gate=='all' and method=='fifo'")
    quarter=RES/"sixhour_flow/canonical/quarter_check/days"
    eligible=sorted(set(dates)&set(receipts.day)&{p.stem for p in quarter.glob("*.parquet")})
    phase=source.rename(columns=dict(date="day",signal_ns="signal",normal_end="end",normal="cash",uid="id"))
    phase=phase.assign(kind="phase",status=1,entry=phase.signal+100_000_000)
    assert phase.day.isin(eligible).all() and (phase.entry<=phase.end).all() and phase.cash.notna().all()
    fifo=pd.concat([pd.read_parquet(OUT/"range_fifo_days"/(d+"_pairs.parquet")) for d in eligible])
    fifo=fifo.query("stage=='touch' and horizon=='landmark'").rename(columns=dict(endX="end",pnlX="cash")).assign(kind="pair")
    fields=["day","id","signal","end","cash","kind","entry","status"]
    corpus=pd.concat([phase[fields],fifo[fields]],ignore_index=True)
    assert not corpus.duplicated(["kind","id"]).any()
    cross=phase.merge(fifo,on=["signal","day"])
    books=[];logs=[]
    for mode in ("phase","pair","first"):
        audit,book=play(corpus,eligible,mode)
        books.append(book);logs.append(audit)
        if mode=="first":
            previous=audit.groupby("day").end.shift()
            assert (previous.isna()|(audit.signal>previous)).all()
    daily=pd.concat(books,ignore_index=True)
    ledger=pd.concat(logs,ignore_index=True)
    baseline=pd.read_parquet(directory/"hybrid_days.parquet")
    baseline=baseline.query("policy=='phase_only' and mode=='normal' and parent=='seed31_oneway0.225'").set_index("date")
    phase_days=daily[daily.policy.eq("phase")].set_index("day").loc[eligible]
    pairs=daily[daily.policy.eq("pair")].set_index("day").loc[eligible]
    np.testing.assert_allclose(phase_days.cash,baseline.loc[eligible].money,equal_nan=True)
    np.testing.assert_array_equal(phase_days.reservations,baseline.loc[eligible].opens)
    np.testing.assert_allclose(pairs.cash,receipts.set_index("day").loc[eligible].cash,equal_nan=True)
    np.testing.assert_array_equal(pairs.reservations,receipts.set_index("day").loc[eligible].orders)
    net=daily.pivot(index="day",columns="policy",values="cash").reindex(dates)
    known=net.notna().all(axis=1)
    results=[];weekly_rows=[];attribution=[]
    for split,left,right in [("all",dates[0],dates[-1]),("spring","2026-04-01","2026-05-31"),
        ("summer","2026-06-01","2026-09-01"),("late","2026-09-02","2026-09-10")]:
        span=list(dates[(dates>=left)&(dates<=right)])
        valid_days=set(known.loc[span][known.loc[span]].index)
        paid=ledger[ledger.day.isin(valid_days)]
        combo=paid[paid.policy.eq("first")]
        local=paid[paid.policy.eq("phase")]
        pair_cash=combo.loc[combo.kind.eq("pair"),"cash"].sum()
        phase_cash=combo.loc[combo.kind.eq("phase"),"cash"].sum()
        lost=local[~local.id.isin(combo.loc[combo.kind.eq("phase"),"id"])]
        np.testing.assert_allclose(phase_cash+lost.cash.sum(),local.cash.sum(),atol=1e-7)
        weekly={}
        for m,g in daily.groupby("policy"):
            re=g.set_index("day").reindex(span)
            good=re.loc[known.loc[span]]
            d=pd.DataFrame(dict(cash=re.cash.where(known.loc[span]),orders=re.real))
            w=weekly_view(d);w=w[w.full_calendar].cash.dropna()
            weekly[m]=w
            weekly_rows.extend(dict(split=split,policy=m,week=str(k),cash=v) for k,v in w.items())
            results.append(dict(split=split,policy=m,expected=len(span),input_sessions=len(set(span)&set(eligible)),
                own_known=re.cash.notna().sum(),common=len(good),net=good.cash.sum(),median_day=good.cash.median(),
                weeks=len(w),median_week=w.median(),positive_weeks=w.gt(1e-8).sum(),worst_day=good.cash.min(),
                reservations=good.reservations.sum(),pair_first=good.pair_first.sum(),phase_entries=good.phase.sum(),
                closed_cycles=good.pair_completed.sum(),real_entries=good.real.sum(),median_entries=good.real.median(),
                days_with_two_or_more=good.real.ge(2).sum(),blocked_by_slot=good.occupied_skips.sum()))
        wp=weekly["first"]-weekly["phase"]
        attribution.append(dict(split=split,extra_pair_cash=pair_cash,retained_phase_cash=phase_cash,
            skipped_phase_events=len(lost),foregone_phase_cash=lost.cash.sum(),
            net_added_to_phase=pair_cash-lost.cash.sum(),median_paired_weekly_gain=wp.median(),
            better_weeks=wp.gt(1e-8).sum(),worse_weeks=wp.lt(-1e-8).sum(),unchanged_weeks=wp.abs().le(1e-8).sum()))
    daily.to_parquet(OUT/"poi_range_phase_days.parquet",index=False)
    ledger.to_parquet(OUT/"poi_range_phase_ledger.parquet",index=False)
    pd.DataFrame(results).to_csv(OUT/"poi_range_phase_accounts.csv",index=False)
    pd.DataFrame(attribution).to_csv(OUT/"poi_range_phase_contributions.csv",index=False)
    pd.DataFrame(weekly_rows).to_csv(OUT/"poi_range_phase_weeks.csv",index=False)
    missing={m:net.index[net[m].isna()&net.index.isin(eligible)].tolist() for m in net}
    (OUT/"poi_range_phase_verification.json").write_text(json.dumps(dict(
        offered_phase=len(phase),offered_pairs=len(fifo),cross_actor_signal_ties=len(cross),expected_weekdays=len(dates),
        observed_session_files=len(eligible),missing_input_sources=sorted(set(dates)-set(eligible)),
        unresolved_cash_on_observed_sessions=missing,standalone_daily_cash_and_reservations_verified_each=len(eligible),
        native_bbo_zero_additional_commission=True,one_slot_held_from_signal=True)),encoding="utf8")


if __name__=="__main__":run()
