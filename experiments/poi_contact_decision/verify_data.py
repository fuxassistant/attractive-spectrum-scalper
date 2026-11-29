"""Independent raw-vector audit of first touch, mandatory trigger, fills and clock latency."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.poi_contact_decision.data import OUT,NS,LATENCY,catalog_for,paths


def check_one(o,t,b,a):
    deadline = o.entry_ns+900*NS
    if o.entry_ns>t[-1]:
        assert o.status=="missing_entry" and o.hold_exit_ns==-1
        return
    ii = t.searchsorted(o.entry_ns,"right")-1
    end = t.searchsorted(deadline,"right")
    vector_t = np.r_[o.entry_ns,t[ii+1:end]]
    paid = a[ii] if o.side==1 else b[ii]
    liq = b if o.side==1 else a
    equity = o.side*(liq[ii:end]-paid)
    mandatory = np.flatnonzero((equity<=-4*NS)|(equity>=8*NS))
    if len(mandatory):
        k = mandatory[0]
        tr,why = vector_t[k],int(np.sign(equity[k]))
    else:
        tr = deadline if deadline<=t[-1] else -1
        why = 0 if tr>=0 else -1
    assert (o.hold_trigger_ns,o.hold_reason)==(tr,why)
    hold_fill = tr+LATENCY if 0<=tr<=t[-1]-LATENCY else -1
    assert o.hold_exit_ns==hold_fill
    def check_fill(ts,expected):
        if ts == -1:
            assert np.isnan(expected)
        else:
            ref=o.side*(liq[t.searchsorted(ts,"right")-1]-paid)/NS
            assert abs(ref-expected)<1e-10
    check_fill(hold_fill,o.hold_cash)
    end_time=min(deadline,tr) if tr>=0 else deadline
    decision=-1
    if np.isnan(o.level):
        why_no="no_level"
    else:
        pass_poi=o.side*(a[ii:end]+b[ii:end]-2*round(o.level*NS))>=0
        if pass_poi[0]:
            why_no="already_crossed_at_entry"
        else:
            touch = np.flatnonzero(pass_poi & (vector_t>o.entry_ns) & (vector_t<end_time))
            if len(touch):
                decision=int(vector_t[touch[0]])
                why_no="contact"
            else:
                why_no="mandatory_first" if tr>=0 else "censored_before_contact"
    assert (o.decision_ns,o.status)==(decision,why_no)
    close_fill = decision+LATENCY if 0<=decision<=t[-1]-LATENCY else -1
    assert o.close_exit_ns==close_fill
    check_fill(close_fill,o.close_cash)
    if o.eligible:
        final=t.searchsorted(decision,"right")-1
        prefix=o.side*(liq[ii:final+1]-paid)/NS
        np.testing.assert_allclose([o.mark,o.mfe,o.mae,o.giveback],
            [prefix[-1],max(0.,prefix.max()),max(0.,-prefix.min()),max(0.,prefix.max())-prefix[-1]])


def check_day(pair,catalog):
    date,d=pair
    tested=0
    timers=[]
    for group,t,b,a in paths.quote_segments(date,d,catalog):
        sample=group.groupby("status").head(1)
        selected=pd.concat([sample,group[group.origin_id.mod(97).eq(0)]],
                           ignore_index=True).drop_duplicates("origin_id")
        for o in selected.itertuples():
            check_one(o,t,b,a)
            tested+=1
        timed=group[(group.hold_reason==0)&group.hold_exit_ns.ge(0)]
        if len(timed):
            fills=timed.hold_exit_ns.to_numpy()
            assert np.array_equal(fills,timed.entry_ns.to_numpy()+900*NS+LATENCY)
            old=t.searchsorted(fills,"right")-1
            nxt=t.searchsorted(fills,"left")
            within=nxt<len(t)
            later=nxt.clip(max=len(t)-1)
            side=timed.side.to_numpy()
            offline=np.where(side==1,b[later]-b[old],a[old]-a[later])/NS
            timers.extend(zip((fills-t[old])/1e6,np.where(within,(t[later]-fills)/1e6,np.nan),
                              np.where(within,offline,np.nan)))
    return tested,timers


def main():
    receipt={}
    for forward,name in [(True,"forward"),(False,"origins")]:
        data=pd.read_parquet(OUT/(name+".parquet"))
        catalog=catalog_for(forward)
        checks=0
        timer=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for n,w in pool.map(lambda pair:check_day(pair,catalog),data.groupby("date")):
                checks+=n
                timer+=w
        timer=np.asarray(timer)
        def dist(values):
            return dict(zip(["median","p95","max"],np.nanquantile(values,[.5,.95,1])))
        counts=data.hold_trigger_ns.ge(0)
        receipt[name]=dict(raw_vector_checks=checks,all_origins=len(data),
            hold_triggers_seen=int(counts.sum()),hold_timers_triggered=int(data.hold_reason.eq(0).sum()),
            timer_fills=len(timer),timer_quote_age_ms=dist(timer[:,0]),ms_to_next_quote=dist(timer[:,1]),
            timer_next_tick_unknown=int(np.isnan(timer[:,2]).sum()),
            timer_next_tick_price_changed=int(np.count_nonzero(np.nan_to_num(timer[:,2]))),
            next_tick_minus_asof_sum=float(np.nansum(timer[:,2])),
            pending_close_crossed_by_later_trigger=int((data.eligible & counts &
                (data.hold_trigger_ns<=data.decision_ns+LATENCY)).sum()),
            eligible_and_missing_close=int((data.eligible & data.close_exit_ns.lt(0)).sum()))
    (OUT/"native_audit.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
