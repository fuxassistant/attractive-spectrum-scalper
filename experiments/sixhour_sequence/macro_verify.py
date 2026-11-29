"""Rebuild selected quote windows from the uncompressed book and audit calendar portfolio differences."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.small_take_player.inputs import book
from experiments.landmark_level_routes.paths import NS,LAT
from .dataset import OUT
from .macro_compute import calendar,trade_inputs
from .macro_schedule import releases,DISCOVERY


def raw_quote(frame,stamp):
    i=frame.available_ns.to_numpy().searchsorted(stamp,"right")-1
    if i<0 or stamp-frame.available_ns.iat[i]>15*NS or stamp>frame.available_ns.iat[-1]:return None
    r=frame.iloc[i]
    if not r.valid or min(r.bid_size,r.ask_size)<=0 or r.bid_nano>=r.ask_nano:return None
    return r.bid_nano/NS,r.ask_nano/NS,int(r.epoch)


def run():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    inv=pd.read_csv(OUT/"macro_control_inventory.csv")
    active=inv[inv.active_schedule]
    official=releases()
    assert len(official)==19 and official.family.value_counts().to_dict()=={"Employment Situation":11,"FOMC":8}
    assert (pd.to_datetime(official.announced)<pd.to_datetime(official.source_day)).all()
    assert (pd.to_datetime(active.announced)<pd.to_datetime(active.day)).all()
    assert active[active.schedule.eq("actual")].day.eq(active[active.schedule.eq("actual")].source_day).all()
    dates=calendar()
    orig=trade_inputs()
    changes=pd.read_parquet(OUT/"macro_changes.parquet")
    windows=pd.read_parquet(OUT/"macro_native_windows.parquet")
    daily=pd.read_parquet(OUT/"macro_account_days.parquet")
    assert set(active.day)<=set(dates.day)
    assert set(changes.day)<=set(active.day)
    assert not changes.duplicated(["id","system","schedule","set_name","rule"]).any()
    assert daily.groupby(["system","schedule","set_name","rule"]).size().eq(len(dates)).all()
    effects=daily[daily.set_name.eq("all")].merge(daily[daily.set_name.eq("exclude_discovery")],
        on=["day","system","schedule","rule"],validate="one_to_one",suffixes=("_all","_exc"))
    changed=effects[~np.isclose(effects.gain_all,effects.gain_exc,equal_nan=True)]
    special=active[active.discovered][["day","schedule"]]
    assert len(changed.merge(special,on=["day","schedule"],how="inner"))==len(changed)
    dormant=daily.merge(active[["day","schedule"]],on=["day","schedule"],how="left",indicator=True)
    dormant=dormant[dormant._merge.eq("left_only")]
    np.testing.assert_allclose(dormant.cash_original,dormant.cash_new,equal_nan=True)
    np.testing.assert_array_equal(dormant.orders_original,dormant.orders_new)
    g=daily[daily.set_name.eq("all")&daily.schedule.eq("actual")]
    selection=set(DISCOVERY)|{"2025-11-20","2026-02-11","2026-03-18","2026-09-04"}
    tested=0;orders=0;gaps=[]
    for day in sorted(selection&set(active.day)):
        raw=book(day)
        for r in windows[(windows.day==day)&windows.schedule.eq("actual")&~windows.known&
                         windows.period.eq("after")&windows.span.eq(10)].itertuples():
            sub=raw[(raw.available_ns>=r.time_ns)&(raw.available_ns<=r.time_ns+10*NS)]
            bad=~sub.valid|sub.bid_nano.le(0)|sub.bid_nano.ge(sub.ask_nano)|sub.bid_size.le(0)|sub.ask_size.le(0)
            first_bad=sub[bad].head(1)
            gaps.append(dict(day=day,within_first_seconds=10,native_quote_count=len(sub),
                book_invalid=int((~sub.valid).sum()),locked_or_crossed=int(sub.bid_nano.ge(sub.ask_nano).sum()),
                missing_or_empty_side=int((sub.bid_size.le(0)|sub.ask_size.le(0)).sum()),
                epochs=int(sub.epoch.nunique()),max_receive_gap_ms=sub.available_ns.diff().max()/1e6,
                earliest_issue_after_ms=float((first_bad.available_ns.iat[0]-r.time_ns)/1e6) if len(first_bad) else None))
        guides=windows[(windows.day==day)&windows.schedule.isin(["actual","earlier60","later60"])&
                       windows.known&windows.span.eq(10)]
        for r in guides.itertuples():
            start=r.time_ns if r.period=="after" else r.time_ns-10*NS
            quoted=np.array([raw_quote(raw,start+k*LAT) for k in range(101)])
            assert quoted.shape==(101,3) and len(set(quoted[:,2]))==1
            b,a=quoted[:,0],quoted[:,1];mid=(b+a)/2
            np.testing.assert_allclose([r.midrange,r.max_spread,r.median_spread,r.max_100ms_exit_move,
                                        r.max_100ms_roundtrip_loss],
                [mid.max()-mid.min(),max(a-b),np.median(a-b),max(0.,max(b[:-1]-b[1:]),max(a[1:]-a[:-1])),
                 max(max(a[:-1]-b[1:]),max(a[1:]-b[:-1]))],atol=1e-7)
            tested+=1
        for (system,rule),cur in g[g.day.eq(day)].groupby(["system","rule"]):
            raw_trades=orig[orig.day.eq(day)&orig.system.eq(system)].sort_values(["signal","id"])
            c=changes[changes.day.eq(day)&changes.schedule.eq("actual")&changes.set_name.eq("all")&
                     changes.rule.eq(rule)&changes.system.eq(system)].set_index("id")
            free=-1;profits=[]
            for r in raw_trades.itertuples():
                if r.signal<free:continue
                if r.id in c.index:
                    change=c.loc[r.id]
                    if not change.keep:continue
                    pnl=change.payout;end=int(change.finish)
                    if change.action=="flatten_open" and np.isfinite(pnl):
                        q0=raw_quote(raw,r.signal+LAT);q1=raw_quote(raw,end)
                        assert q0 and q1 and q0[2]==q1[2]
                        expect=q1[0]-q0[1] if r.side>0 else q0[0]-q1[1]
                        assert abs(pnl-expect)<1e-7
                        orders+=1
                else:pnl=r.base;end=r.base_end
                profits.append(pnl)
                free=end if np.isfinite(pnl) else np.iinfo(np.int64).max
            assert len(profits)==cur.orders_new.iat[0]
            np.testing.assert_allclose(np.sum(profits),cur.cash_new.iat[0],atol=1e-7,equal_nan=True)
    result=dict(official_release_dates=len(official),actual_active_dates=int(active.schedule.eq("actual").sum()),
                exact_uncompressed_windows=tested,native_flatten_orders_on_six_selected_dates=orders,
                discrepancy_changes_only_on_discovery_dates=True,all_non_event_days_equal=True,
                actual_quote_audit_dates=sorted(selection&set(active.day)),incomplete_release_windows=gaps)
    (OUT/"macro_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":run()
