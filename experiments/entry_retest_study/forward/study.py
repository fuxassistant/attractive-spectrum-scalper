"""Frozen pre-September parent and four frozen retest controllers, constant one unit."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from native_inputs import DATES, DEST, KNOWN, MAP, PORT, ROOT, read_book
from experiments.entry_retest_study import paths, policy
from experiments.trader_learning_study.protection.decomposed.study import predict as predict_pullback
sys.path.insert(0,str(PORT))
import native_math as native
import rebuild_example as rebuild
import score as parent_score

KEY=["date","signal_ns","scale","family"]
SCHEMA=json.loads((PORT/"schema.json").read_text())
ORIGINAL=json.loads((PORT/"native/example.json").read_text())


@lru_cache(maxsize=4)
def capture_data(utc):
    if utc=="2026-08-31":
        day="2026-09-01"
        q=pd.read_parquet(PORT/"native"/f"quotes_{day}.parquet").query("utc_date==@utc").copy()
        for s in ["bid","ask"]:
            q[s+"_nano"]=q[s+"_tick"].astype(np.int64)*100_000_000
        return (q,pd.read_parquet(PORT/"native"/f"admission_{utc}.parquet"),
                pd.read_parquet(PORT/"native"/f"trades_{utc}.parquet"),
                pd.read_parquet(PORT/"native"/f"bars_{utc}.parquet"),ORIGINAL["market"][utc])
    folder=DEST/"native"/utc
    return (*[pd.read_parquet(folder/file) for file in ["quotes.parquet","admission.parquet",
              "trades.parquet","bars.parquet"]],json.loads((folder/"receipt.json").read_text()))


def capture(catalog,utc,lo,hi):
    q,ad,tr,_,selector=capture_data(utc)
    selected=q[q.available_ns.ge(lo) & q.available_ns.lt(hi)]
    return ({k:selected[k].to_numpy() for k in ["available_ns","bid_nano","ask_nano","epoch","segment_start"]},
            ad,ad,pa.Table.from_pandas(tr[tr.ts_recv.ge(lo)&tr.ts_recv.lt(hi)],preserve_index=False),selector)


def minutes(utc):
    _,_,tr,b,sel=capture_data(utc)
    b=b.copy()
    t=b.t_ns.to_numpy(); tt=tr.ts_recv.to_numpy()
    qty=tr["size"].to_numpy();side=tr.side.to_numpy();px=tr.price.to_numpy()
    left=tt.searchsorted(t-native.MIN,"right")
    right=tt.searchsorted(t,"right")
    for name,v in [("qty",qty),("turnover",qty*px),("imb",qty*np.select([side==66,side==65],[1,-1],0))]:
        cs=np.r_[0,v.cumsum()]
        b[name]=cs[right]-cs[left]
    b["symbol"]=sel["symbol"]; b["utc_date"]=utc; b["selector_ns"]=sel["selection_available_ns"]
    b["valid"] &= b.coverage.ge(.98) & b.l.gt(0) & b.h.ge(b.l)
    return b


def build(checkpoints=None):
    dates=[KNOWN,*DATES]
    # Only observed previous calendar sessions may contribute prior-day fields.
    summaries=pd.read_csv(ROOT/"research_results/gc_session_trend_20261124/data/sessions.csv")
    summaries=summaries[summaries.date<KNOWN]
    frames=[]
    availability=[]
    catalog={u:({"key":u,"market_payloads":{"quotes.parquet":"native"},"feature_sha256":"native"},
                {"file":{"sha256":"native"}}) for u in ["2026-08-31",*dates]}
    for day in dates:
        cash_at_signal=native.cash_at_signal
        def native_settlement(t,bid,ask,at,reverse,side):
            record=cash_at_signal(t,bid,ask,at,reverse,side)
            due=record["entry_ns"]+900*paths.NS
            trigger=max(record["entry_ns"],reverse) if reverse is not None and reverse<due else due
            record["trigger_ns"]=trigger
            record["support_end_ns"]=int(t[-1])
            record["flip_before_support_end"]=reverse is not None and reverse<=t[-1]
            return record
        with patch.object(native,"capture",capture), patch.object(native,"cash_at_signal",native_settlement):
            rows,stats,_,_=native.day_rows(day,catalog)
            if checkpoints is not None and day in checkpoints:
                cutoff=checkpoints[day]
                rows,_,_,_=native.day_rows(day,catalog,cutoff=cutoff)
        raw=pd.DataFrame(rows).sort_values(["signal_ns","scale","family"]).reset_index(drop=True)
        if len(raw):
            native.add_previous(raw,summaries)
            previous=(pd.Timestamp(day)-pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            availability.append(dict(day=day,expected_previous=previous,observed_previous=bool(
                (summaries.date.eq(previous)&summaries.symbol.eq("GCZ6")).any())))
            raw["origin_id"]=len(frames)*1_000_000+np.arange(len(raw))
            settled=raw[raw.exit_ns.ge(0)][["origin_id","exit_ns"]].rename(columns={"exit_ns":"closed_ns"})
            mask=rebuild.one_position(raw,settled,list(zip(raw.scale,raw.family)),np.ones(len(raw),dtype=bool))
            o=raw[mask].reset_index(drop=True)
            start,end=native.session_bounds_ns(day)
            utc_dates=pd.date_range(pd.Timestamp(start,tz="UTC").normalize(),pd.Timestamp(end-1,tz="UTC").normalize()).strftime("%Y-%m-%d")
            b=pd.concat([minutes(u) for u in utc_dates if u in catalog])
            if checkpoints is not None and day in checkpoints:
                b=b[b.available_ns.le(checkpoints[day])]
            f=native.generate(o,b)
            extra=[k for k in f if k.startswith(("c_","t_","o_")) or k=="session_bucket"]
            o=pd.concat([o,f[extra]],axis=1)
            o["m_scale"]=o.scale;o["m_side"]=o.side;o["m_confirmation"]=o.family.map({"trend2":2,"trend3":3})
            o[SCHEMA["break_features"]]=o[SCHEMA["break_features"]].astype("float32")
            frames.append(o)
            print(day,len(o),"slots",flush=True)
        summaries=pd.concat([summaries,pd.DataFrame(stats)],ignore_index=True)
    if checkpoints is None:
        pd.DataFrame(availability).to_csv(DEST/"previous_sessions.csv",index=False)
    return pd.concat(frames,ignore_index=True)


def score_inputs(frame):
    cols=SCHEMA["identity"]+SCHEMA["break_features"]
    known=frame[frame.date==KNOWN].sort_values(KEY).reset_index(drop=True)
    ref=pd.read_parquet(PORT/"example_inputs.parquet").query("date==@KNOWN").sort_values(KEY).reset_index(drop=True)
    assert len(ref)==len(known)==156
    assert known[KEY].equals(ref[KEY]) or known[KEY].to_dict("records")==ref[KEY].to_dict("records")
    differences={}
    for col in SCHEMA["break_features"]:
        v=known[col].to_numpy();w=ref[col].to_numpy()
        if not np.allclose(v,w,equal_nan=True,rtol=0,atol=1e-6):
            differences[col]=int((~np.isclose(v,w,atol=1e-6,rtol=0,equal_nan=True)).sum())
    if differences:
        raise ValueError(f"Known day feature differences: {differences}")
    score=parent_score.score(frame[cols])
    z=known[["origin_id",*KEY]].merge(score,on="origin_id",suffixes=("","_score")).sort_values(KEY)
    refscore=parent_score.score(ref[cols]).set_index("origin_id").loc[ref.origin_id]
    np.testing.assert_allclose(z.p_follow,refscore.p_follow,atol=1e-9)
    return score,dict(controls=len(ref),verified_features=len(SCHEMA["break_features"]),verified_scores=len(z))


def populations(frame,score):
    o=frame.merge(score[["origin_id","action","asked","p_follow","priority"]],on="origin_id",validate="one_to_one")
    o=o[o.date.ne(KNOWN)&o.action.ne(0)].sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    o["side_actual"]=o.side*o.action
    o["entry_confidence"]=(o.p_follow-.5).abs()
    o["cash_base"]=np.where(o.side_actual==1,o.long,o.short)
    o["exit_base"]=o.exit_ns
    records=[]
    for utc,group in o.groupby("utc_date"):
        q=read_book(utc)
        prints={k:capture_data(utc)[2][k].to_numpy() for k in ["ts_recv","size","side"]}
        runs={q["available_ns"][a]:(a,b) for a,b in paths.parent.historical.archive.runs(q)}
        for r in group.itertuples():
            a,b=runs[r.segment_start]
            local={k:v[a:b] for k,v in q.items()}
            t=local["available_ns"]
            end=r.trigger_ns
            assert r.support_end_ns==t[-1]
            assert (end+paths.LATENCY if end+paths.LATENCY<=t[-1] else -1)==r.exit_ns
            early=paths.pullback(t,local["bid_nano"],local["ask_nano"],r.entry_ns,end,r.side_actual)
            result=dict(origin_id=r.origin_id,decision_ns=-1,retest_ns=-1,exit_close=r.exit_ns,cash_close=r.cash_base)
            if early:
                result.update(early)
                row=SimpleNamespace(**{**r._asdict(),**early})
                rt=paths.retest(local,prints,row,end)
                if rt:
                    result.update(rt)
                    at=rt["retest_ns"];cut=t.searchsorted(at,"right")
                    j=prints["ts_recv"].searchsorted(at,"left")
                    assert rt==paths.retest({k:v[:cut] for k,v in local.items()},
                                             {k:v[:j] for k,v in prints.items()},row,at+1)
                    close=at+paths.LATENCY
                    if close<=t[-1]:
                        k=t.searchsorted(close,"right")-1;i=t.searchsorted(r.entry_ns,"right")-1
                        bid,ask=local["bid_nano"],local["ask_nano"]
                        money=(bid[k]-ask[i] if r.side_actual==1 else bid[i]-ask[k])/paths.NS
                        result.update(exit_close=close,cash_close=money)
                    else:
                        result.update(exit_close=-1,cash_close=np.nan)
            records.append(result)
    d=o.merge(pd.DataFrame(records),on="origin_id",validate="one_to_one")
    for col in [*paths.EARLY_FEATURES,*paths.RETEST_FEATURES]:
        if col not in d: d[col]=np.nan
    return d


def accounts(d):
    rows=[]
    models=joblib.load(paths.OUT/"policy/last_models.joblib")
    event=d.retest_ns.ge(0)
    choices={"hold":np.zeros(len(d),bool),"always_close":event.to_numpy(),
             "fast_rule":(event & d.retest_seconds.le(10)).to_numpy()}
    prior=pd.read_parquet(paths.OUT/"policy/predictions.parquet",columns=["policy","fold_id","score"])
    prior_values=prior.loc[prior.policy.eq("prior") & prior.fold_id.eq(43),"score"].dropna().unique()
    assert len(prior_values)==1
    choices["prior"]=event.to_numpy() & (prior_values[0]>0)
    pre_model=joblib.load(ROOT/"research_results/trader_learning_study/protection/decomposed/last_fold.joblib")
    pull=d.decision_ns.ge(0)
    pre=predict_pullback(pre_model,d.loc[pull,paths.EARLY_FEATURES])
    score=np.full(len(d),np.nan)
    score[pull]=pre[:,2]*pre[:,4]-pre[:,0]*pre[:,3]
    d["precommit_margin"]=score
    choices["precommit_pullback"]=event.to_numpy()&(score>0)
    for label,(_,cols,bundle) in models.items():
        mask=np.zeros(len(d),bool); margin=np.full(len(d),np.nan)
        if event.any():
            pred=policy.predict_value(bundle,d.loc[event,cols])
            margin[event]=pred[:,0]*pred[:,2]-pred[:,1]*pred[:,3]
            mask[event]=margin[event]>0
        d[label+"_margin"]=margin
        choices[label]=mask
    for name,mask in choices.items():
        exits=np.where(mask,d.exit_close,d.exit_base)
        net=np.where(mask,d.cash_close,d.cash_base)
        held=policy.queue(d.signal_ns.to_numpy(),exits,d.asked.ne(0).to_numpy())
        ledger=d.loc[held,["origin_id","date","signal_ns","entry_ns","decision_ns","retest_ns","side_actual"]].copy()
        ledger["policy"]=name;ledger["closed_early"]=mask[held];ledger["net"]=net[held]
        ledger["exit_ns"]=exits[held]
        rows.append(ledger)
    log=pd.concat(rows,ignore_index=True)
    log.to_parquet(DEST/"ledger.parquet",index=False)
    stats=log.groupby("policy").agg(admitted=("net","size"),known=("net","count"),known_net=("net","sum"),
                                   closed_early=("closed_early","sum"))
    stats["unknown"]=stats.admitted-stats.known
    stats.to_csv(DEST/"accounts.csv")
    dates=d.date.to_numpy()
    retest=np.flatnonzero(event&d.asked.ne(0))
    draws=[]
    for k in sorted({int((mask & d.asked.ne(0)).sum()) for mask in choices.values()}):
        for pick in combinations(retest,k):
            on=np.zeros(len(d),bool);on[list(pick)]=True
            ends=np.where(on,d.exit_close,d.exit_base)
            net=np.where(on,d.cash_close,d.cash_base)
            held=policy.queue(d.signal_ns.to_numpy(),ends,d.asked.ne(0).to_numpy())
            draws.append(dict(assigned=k,dates=",".join(sorted(dates[on])),known_net=float(np.nansum(net[held])),
                              positions=int(held.sum()),unknown=int((held&~np.isfinite(net)).sum())))
    permutations=pd.DataFrame(draws)
    nulls=[]
    for name,on in choices.items():
        assignment=on & d.asked.ne(0)
        eq=permutations[permutations.assigned==assignment.sum()]
        by_date=eq[eq.dates==",".join(sorted(dates[assignment]))]
        for tag,null in [("all",eq),("date",by_date)]:
            observed=stats.loc[name,"known_net"]
            nulls.append(dict(policy=name,strata=tag,choices=len(null),null_mean=null.known_net.mean(),
                              delta=observed-null.known_net.mean(),
                              fraction_ge=np.mean(null.known_net>=observed-1e-8)))
    pd.DataFrame(nulls).to_csv(DEST/"exact_random.csv",index=False)
    print(stats,flush=True)
    return stats


def main():
    d=build()
    scores,receipt=score_inputs(d)
    frame=populations(d,scores)
    stats=accounts(frame)
    # Freeze one actual decision cutoff per day with accepted parent proposals.
    checkpoints=frame.groupby("date").signal_ns.median().astype("int64").to_dict()
    for day in checkpoints:
        actual=frame.loc[frame.date.eq(day),"signal_ns"].sort_values().to_numpy()
        checkpoints[day]=int(actual[(len(actual)-1)//2])
    prefix=build(checkpoints)
    nchecked=0
    for day,cut in checkpoints.items():
        got=prefix[prefix.date.eq(day)&prefix.signal_ns.le(cut)].sort_values(KEY)
        ref=d[d.date.eq(day)&d.signal_ns.le(cut)].sort_values(KEY)
        assert got[KEY].to_dict("records")==ref[KEY].to_dict("records")
        np.testing.assert_allclose(got[SCHEMA["break_features"]],ref[SCHEMA["break_features"]],
                                   rtol=0,atol=1e-6,equal_nan=True)
        nchecked+=len(got)
    checks=[]
    for day,g in frame.groupby("date"):
        ad=capture_data(day)[1]
        idx=ad.available_ns.searchsorted(g.signal_ns,"right")-1
        matched=ad.original_current_minute.iloc[idx].to_numpy()==ad.entry_allowed.iloc[idx].to_numpy()
        checks.append(dict(day=day,candidates=len(g),same_admission=int(matched.sum()),
                  retests=int(g.retest_ns.ge(0).sum()),same_at_retest=int((matched&g.retest_ns.ge(0)).sum())))
    frame.to_parquet(DEST/"decisions.parquet",index=False)
    scores.to_parquet(DEST/"parent_scores.parquet",index=False)
    receipt.update(dates=DATES,prefixes=checkpoints,all_prefix_inputs=nchecked,calendar_checks=checks,
                   candidates=int(d.date.ne(KNOWN).sum()),proposed=len(frame),asked=int(frame.asked.ne(0).sum()),
                   pullbacks=int(frame.decision_ns.ge(0).sum()),retests=int(frame.retest_ns.ge(0).sum()),
                   requested_retests=int((frame.retest_ns.ge(0)&frame.asked.ne(0)).sum()),
                   known_cash=stats.known_net.to_dict())
    (DEST/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
