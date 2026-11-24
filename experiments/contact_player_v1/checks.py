"""Independent quote-side arithmetic and attribution of the cost of waiting at a GC wall."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from experiments.landmark_rules_v1 import context

OUT = Path("research_results/contact_player_v1")
SECOND = 1_000_000_000
FEE = .30


def _leg(day, lookup, origin, trigger, side, lo, hi):
    """Scalar check using source epoch and lookups at exact seconds, without the execution kernel."""
    first = lookup[origin]
    def quote(offset):
        i = lookup.get(origin + offset * SECOND)
        if i is None or day["epoch"][i] != day["epoch"][first] or not day["quote_valid"][i]:
            return None
        return (day["bid"][i],day["ask"][i])

    start = trigger + 1
    pair = quote(start)
    result = dict(net=np.nan, entry=np.nan, exit=np.nan, fill_offset=-1, reason="gap")
    if pair is None:
        return result
    entry = pair[1] if side == 1 else pair[0]
    result["entry"] = entry
    for i in range(start, 539):
        pair = quote(i)
        if pair is None:
            return result
        bid, ask = pair
        mark = bid if side == 1 else ask
        middle = (bid+ask)/2
        width = hi-lo
        pos = (middle-lo)/width
        stop = lo-.12*width if side == 1 else hi+.12*width
        reason = None
        if side*(mark-stop)<=0:
            reason="stop"
        elif i==538:
            reason="deadline"
        elif pos<=-.20 or pos>=1.20:
            reason="break"
        elif side*(mark-(hi+lo)/2)>=0:
            reason="target"
        elif i-start>=120:
            reason="timeout"
        if reason is None:
            continue
        next_pair = quote(i+1)
        if next_pair is None:
            return result
        exit_price = next_pair[0] if side==1 else next_pair[1]
        return dict(net=side*(exit_price-entry)-FEE,entry=entry,exit=exit_price,fill_offset=i+1,reason=reason)
    return result


def source_path(date):
    places=[context.ROOT,Path("research_results/landmark_rules_v1/feb_days"),OUT/"archives"]
    for place in places:
        if (place/date/"fast.parquet").is_file():
            return (place/date).resolve()
    dates=list((OUT/"archives").glob("**/"+date+"/fast.parquet"))
    if len(dates)==1:
        return dates[0].parent.resolve()
    raise FileNotFoundError(date)


def marks(day, lookup, origin, offset, side, center):
    i=lookup[origin+offset*SECOND]
    bid,ask=day["bid"][i],day["ask"][i]
    assert day["quote_valid"][i]
    mid=(bid+ask)/2
    spread=ask-bid
    return dict(mid=mid, spread=spread,
                room=side*(center-mid)-spread-FEE)


def opportunity_check(frame):
    counters=[]
    metrics=[]
    for date,g in frame.groupby("date"):
        source=source_path(date)
        day=context.load_day(source)
        lookup={v:i for i,v in enumerate(day["t_ns"])}
        matched=0
        for row in g.itertuples():
            origin=int(row.anchor_ns)-SECOND
            anchor_i=lookup[origin]
            lo=day["B"][anchor_i]
            hi=day["C"][anchor_i]
            assert np.isfinite([lo,hi]).all() and lo<hi
            center=.5*(lo+hi)
            side=int(row.side)
            j=int(row.touch_offset)
            z=_leg(day,lookup,origin,j,side,lo,hi)
            np.testing.assert_allclose(z["net"],row.now_net,atol=1e-8,equal_nan=True)
            np.testing.assert_allclose([z["entry"], z["exit"]], [row.now_entry_price,row.now_exit_price],atol=1e-8,equal_nan=True)
            if np.isfinite(z["net"]):
                assert row.now_entry_fill==j+1 and row.now_exit_fill==z["fill_offset"] and row.now_exit_signal==z["fill_offset"]-1
                assert row.now_reason==z["reason"]
            touch=marks(day,lookup,origin,j,side,center)
            meta=dict(date=date,anchor_ns=row.anchor_ns,side=side,touch_offset=j,
                      touch_spread=touch["spread"],touch_room=touch["room"],
                      wait_state=row.wait_state,now=row.now_net,wait=row.wait_net,
                      wait_gap=False,latency_fill_cost=np.nan)
            if np.isfinite(z["entry"]):
                quoted=touch["mid"]+side*.5*touch["spread"]
                meta["latency_fill_cost"]=side*(z["entry"]-quoted)
            if row.response_offset>=0:
                k=int(row.response_offset)
                assert j<k<=j+12
                rv=_leg(day,lookup,origin,k,side,lo,hi)
                np.testing.assert_allclose(rv["net"],row.wait_net,atol=1e-8,equal_nan=True)
                np.testing.assert_allclose([rv["entry"],rv["exit"]], [row.wait_entry_price,row.wait_exit_price],atol=1e-8,equal_nan=True)
                if np.isfinite(rv["net"]):
                    assert row.wait_entry_fill==k+1 and row.wait_exit_fill==rv["fill_offset"] and row.wait_exit_signal==rv["fill_offset"]-1
                    assert row.wait_reason==rv["reason"]
                h=marks(day,lookup,origin,k,side,center)
                meta.update(delay=k-j,response_spread=h["spread"],
                            response_room=h["room"],room_eroded=touch["room"]-h["room"],
                            midpoint_move=side*(h["mid"]-touch["mid"]),
                            spread_change=h["spread"]-touch["spread"])
                assert np.isclose(meta["room_eroded"],meta["midpoint_move"]+meta["spread_change"])
                matched+=1
            elif row.wait_state=="gap":
                assert np.isnan(row.wait_net)
                meta["wait_gap"]=True
            else:
                assert row.wait_net==0.,(date,row.anchor_ns,row.wait_state)
            metrics.append(meta)
        counters.append(dict(date=date,contacts=len(g),confirmations=matched))
    d=pd.DataFrame(metrics)
    return d,pd.DataFrame(counters)


def reports(d):
    rows=[]
    conditions={"aug27_28":d.date.isin(["2026-08-27","2026-08-28"]),
                "feb":d.date.str.startswith("2026-02"),
                "aug_training":d.date.between("2026-08-20","2026-08-25"),
                "calibration":d.date=="2026-08-26",
                "new_forward":d.date.gt("2026-08-28")}
    for name,mask in conditions.items():
        g=d[mask]
        if g.empty:
            continue
        confirmed=g[g.delay.notna()]
        paired=confirmed.dropna(subset=["now","wait"])
        both=g.dropna(subset=["now","wait"])
        failed=both[both.delay.isna()]
        rows.append(dict(period=name,touches=len(g),responses=len(confirmed),unknown_response=g.wait_gap.sum(),
            room_touch_all=g.touch_room.median(),touch_spread_all=g.touch_spread.median(),
            matched=len(paired),lost_room_mean=confirmed.room_eroded.mean(),lost_room_median=confirmed.room_eroded.median(),
            price_part=confirmed.midpoint_move.mean(),spread_part=confirmed.spread_change.mean(),
            lag_seconds=confirmed.delay.median(),touch_room_paired_obs=confirmed.touch_room.median(),
            response_room_paired_obs=confirmed.response_room.median(),positive_room_before=(confirmed.touch_room>0).sum(),
            positive_room_after=(confirmed.response_room>0).sum(),
            room_after_if_exit_at_center=(confirmed.response_room+.5*confirmed.response_spread>0).sum(),
            room_before_if_exit_at_center=(confirmed.touch_room+.5*confirmed.touch_spread>0).sum(),exposed_unknown_now=g.now.isna().sum(),
            exposed_unknown_wait=g.wait.isna().sum(),known_both=len(both),
            enter_now=both.now.sum(),wait_on_same=both.wait.sum(),
            wait_minus_now=both.wait.sum()-both.now.sum(),delay_delta_known=paired.wait.sum()-paired.now.sum(),
            no_confirmation_avoided=-failed.now.sum(),mean_delayed_fill_slippage=g.latency_fill_cost.mean()))
        np.testing.assert_allclose(rows[-1]["wait_minus_now"],
            rows[-1]["delay_delta_known"]+rows[-1]["no_confirmation_avoided"],atol=1e-8)
    return pd.DataFrame(rows)


def run():
    data=pd.read_parquet(OUT/"opportunities.parquet")
    assert not data.duplicated(["date","anchor_ns"]).any()
    facts,counts=opportunity_check(data)
    facts.to_parquet(OUT/"audit_contacts.parquet",index=False)
    counts.to_csv(OUT/"audit_ledger_counts.csv",index=False)
    summary=reports(facts)
    summary.to_csv(OUT/"audit_confirmation_cost.csv",index=False)
    audit=dict(model=check_model(data),prefix=check_prefix(data),slots=len(data),confirmations=int(data.response_offset.ge(0).sum()))
    (OUT/"independent_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    selection_diagnostics(data)
    oracle(data)
    print(summary.to_string(index=False))


def check_model(data):
    import hashlib
    import joblib
    from . import learn,tape
    bundle=joblib.load(OUT/"actors.joblib")
    receipt=json.loads((OUT/"learner.json").read_text())
    assert receipt["model_sha"]==hashlib.sha256((OUT/"actors.joblib").read_bytes()).hexdigest()
    assert max(receipt["fit_dates"])<receipt["cal_date"]<min(learn.TEST)
    held=data[data.date.ge(min(learn.TEST))]
    assert len(held)>0
    results=[]
    for name,actor in bundle["actors"].items():
        pure_touch=list(dict.fromkeys(actor["now"]["cols"]+actor["wait"]["positive"]["cols"]+actor["wait"]["active"]["cols"]))
        pure_resp=actor["response"]["cols"]
        assert set(pure_touch)<=set(tape.TOUCH_GROUPS["rich"]) and set(pure_resp)<=set(tape.RESPONSE_GROUPS["rich"])
        assert all(f["prior_last"]<f["date"]<=max(receipt["fit_dates"]) for f in actor["folds"])
        for mode in learn.MODES:
            actions,value,waiting=learn.choose_touch(actor,held,mode)
            masked=learn.choose_touch(actor,held[pure_touch],mode)
            assert np.array_equal(actions,masked[0])
            np.testing.assert_allclose([value,waiting],masked[1:])
            observed=held[held.wait_state.eq("confirmed")]
            before=learn.choose_response(actor,observed,mode)
            after=learn.choose_response(actor,observed[pure_resp],mode)
            assert np.array_equal(before[0],after[0])
            np.testing.assert_allclose(before[1],after[1])
            results.append(dict(model=name,mode=mode,
                touch_without_future_cols=len(held),response_without_future_cols=len(observed)))
    return dict(fit_dates=receipt["fit_dates"],cal_date=receipt["cal_date"],
                test_dates=sorted(held.date.unique().tolist()),model_sha=receipt["model_sha"],frozen_choices=results)


def check_prefix(data):
    from . import tape
    results=[]
    # Probe two positions/dates per regime, slicing the already-published day state.
    for date in ["2026-02-03","2026-08-26","2026-08-27","2026-08-28","2026-08-31","2026-09-01"]:
        group=data[data.date.eq(date)]
        if group.empty:
            continue
        day=context.load_day(source_path(date))
        for state_type in ("confirmed","expired","gap","invalidated"):
            cases=group[group.wait_state.eq(state_type)]
            if not len(cases):
                continue
            r=cases.iloc[len(cases)//2]
            origin=int(r.anchor_ns)-SECOND
            work=[(int(r.touch_offset),tape.TOUCH_GROUPS["rich"],"touch")]
            if r.response_offset>=0:
                work.append((int(r.response_offset),tape.RESPONSE_GROUPS["rich"],"response"))
            for off,cols,phase in work:
                times=day["t_ns"]
                start=times.searchsorted(origin)
                end=times.searchsorted(origin+off*SECOND,side="right")
                tiny={k:v[start:end] if isinstance(v,np.ndarray) and v.shape[0]==len(times) else v for k,v in day.items()}
                _,items=tape.build_day(tiny,date)
                part=pd.DataFrame(items)
                same=part[part.anchor_ns.eq(r.anchor_ns)]
                assert len(same)==1
                np.testing.assert_allclose(same[cols].to_numpy(float).ravel(),r[cols].to_numpy(float),atol=1e-7,equal_nan=True)
                results.append(dict(date=date,anchor_ns=int(r.anchor_ns),phase=phase,seconds=off,columns=len(cols)))
    return results



def permutation_value(cash,chosen,dates,rng):
    """All shadow outcomes are known in this retrospective diagnostic subset only."""
    if not len(chosen):
        return dict(n=0,played=0,actual=0.,random_mean=0.,q025=0.,q975=0.,actual_minus_mean=0.)
    idx=np.arange(len(chosen))
    actual=cash[idx,chosen].sum()
    mixed=np.zeros(2000)
    for date in sorted(set(dates)):
        rows=np.flatnonzero(dates==date)
        perm=np.argsort(rng.random((len(mixed),len(rows))),axis=1)
        mixed+=cash[rows[None,:],chosen[rows][perm]].sum(axis=1)
    return dict(n=len(idx),played=int((chosen>0).sum()),actual=actual,random_mean=mixed.mean(),
                q025=np.quantile(mixed,.025),q975=np.quantile(mixed,.975),actual_minus_mean=actual-mixed.mean())


def selection_diagnostics(data):
    from . import learn
    import joblib
    rng=np.random.default_rng(53241)
    learned=joblib.load(OUT/"actors.joblib")["actors"]
    result=[]
    for period,days in learn.periods().items():
        d=data[data.date.isin(days)]
        if not len(d):continue
        for label in ("geometry","rich"):
            actor=learned[label]
            for mode in learn.MODES:
                action,_,_=learn.choose_touch(actor,d,mode)
                reached=d.wait_state.eq("confirmed").to_numpy()
                reply=np.zeros(len(d),bool)
                reply[reached]=learn.choose_response(actor,d[reached],mode)[0]
                wait=learn.value_of_wait(d,reply)
                known=d.now_net.notna()&np.isfinite(wait)
                values=np.column_stack([np.zeros(known.sum()),d.now_net[known],wait[known]])
                chosen=np.where(action=="now",1,np.where(action=="wait",2,0))[known]
                result.append(dict(period=period,model=label,mode=mode,stage="touch",
                    **permutation_value(values,chosen,d.date[known].to_numpy(),rng)))
    pd.DataFrame(result).to_csv(OUT/"audit_rule_assignment.csv",index=False)


def oracle(data):
    from . import learn
    rows=[]
    for period,days in learn.periods().items():
        d=data[data.date.isin(days)]
        c=d[d[["now_net","wait_net"]].notna().all(axis=1)]
        if not len(c):continue
        top=c[["now_net","wait_net"]].max(axis=1).clip(0)
        rows.append(dict(period=period,contacts=len(d),common_known=len(c),
                        net_now=c.now_net.sum(),net_wait=c.wait_net.sum(),
                        n_any_profitable=(top>1e-8).sum(),n_only_now=((c.now_net>1e-8)&(c.wait_net<=1e-8)).sum(),
                        n_only_wait=((c.wait_net>1e-8)&(c.now_net<=1e-8)).sum(),
                        n_both=((c.wait_net>1e-8)&(c.now_net>1e-8)).sum(),oracle_sum=top.sum()))
    pd.DataFrame(rows).to_csv(OUT/"audit_oracle.csv",index=False)


if __name__=="__main__":
    run()



