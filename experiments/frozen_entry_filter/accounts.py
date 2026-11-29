"""Single-position replay and three frequency controls for the frozen September gate."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.frozen_entry_filter.freeze import encoded_rule, frozen_rule

RESULTS = ROOT / "research_results"
OUT = RESULTS / "frozen_entry_filter"
STRATA = ["scale", "family", "side", "session_bucket"]
CONTROLS = ["requests", "executed", "causal"]
MEASURES = ["requests", "admitted", "entry_known", "cash_known", "unknown", "known_cash"]
N_DRAWS = 2048
SEED = 270911
LATENCY = 100_000_000


@njit(cache=True)
def occupy(signal, end, request):
    picked = np.zeros(len(signal),dtype=np.bool_)
    free = -1
    for i in range(len(signal)):
        if request[i] and signal[i]>=free:
            picked[i]=True
            free=end[i]
    return picked


def independently_occupy(frame, request):
    indices = np.flatnonzero(request)
    signal = frame.signal_ns.to_numpy()
    end = frame.book_until.to_numpy()
    chosen = []
    cursor = 0
    while cursor < len(indices):
        i = indices[cursor]
        chosen.append(i)
        cursor = signal[indices].searchsorted(end[i])
    return np.array(chosen, dtype=int)


def old_input():
    frame = pd.read_parquet(RESULTS/"poi_contact_decision/forward.parquet")
    path = RESULTS/"renko_passage_atlas/forward"
    spread = pd.read_parquet(path/"parent.parquet", columns=["origin_id","x_spread"])
    move = pd.read_parquet(path/"map_features.parquet", columns=["origin_id","prior_seconds"])
    return frame.drop(columns=["prior_seconds"]).merge(spread,on="origin_id",validate="one_to_one").merge(
        move,on="origin_id",validate="one_to_one")


def request_flags(frame, strict):
    if "x_spread_nano" not in frame and strict:
        source=frame.x_spread.to_numpy(float)
        ticks=np.rint(source*10)
        np.testing.assert_allclose(ticks,source*10,rtol=0,atol=2e-5,equal_nan=True)
        frame=frame.assign(x_spread_nano=ticks*100_000_000)
    return (frozen_rule(frame) if strict else encoded_rule(frame)).to_numpy(bool)


def causal_rates(strict):
    old_bank = RESULTS/"poi_contact_decision/entry_plan/forward_cells.csv"
    cutoff = int(pd.read_csv(old_bank).cutoff_ns.min())
    hist = pd.read_parquet(RESULTS/"gc_weekly_sequence_20261124/data/meta.parquet",
                           columns=["origin_id","scale","family","side","session_bucket","signal_ns","x_spread"])
    lo = cutoff - 56*86_400_000_000_000
    hist = hist.loc[hist.signal_ns.ge(lo) & hist.signal_ns.lt(cutoff)].copy()
    geometry = pd.read_parquet(RESULTS/"renko_passage_atlas/map_features.parquet",columns=["origin_id","prior_seconds"])
    hist = hist.merge(geometry,on="origin_id",validate="one_to_one")
    hist["request"]=request_flags(hist,strict)
    return hist.groupby(STRATA).request.agg(["sum","size","mean"]).reset_index()


def prepare(frame, calendar):
    frame = frame.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    assert frame.origin_id.is_unique
    assert frame.entry_known.notna().all()
    assert frame.signal_ns.is_monotonic_increasing and set(frame.date)<=set(calendar)
    assert (frame.entry_ns == frame.signal_ns+LATENCY).all()
    assert frame.hold_cash.notna().equals(frame.hold_exit_ns.ge(0))
    assert frame.loc[~frame.entry_known,"hold_cash"].isna().all()
    frame["book_until"] = np.where(frame.hold_exit_ns.ge(0),frame.hold_exit_ns,frame.entry_ns+900_100_000_000)
    assert frame.book_until.gt(frame.signal_ns).all()
    bounds=frame.groupby("date",sort=True).agg(first=("signal_ns","min"),last=("book_until","max"))
    assert np.all(bounds["last"].to_numpy()[:-1]<=bounds["first"].to_numpy()[1:])
    frame["hour_utc"]=pd.to_datetime(frame.entry_ns,unit="ns",utc=True).dt.hour
    return frame


def drawdown(cash):
    if len(cash)==0:
        return 0.
    balance=np.r_[0.,np.cumsum(cash)]
    return float((np.maximum.accumulate(balance)-balance).max())


def deterministic(frame, request, policy, calendar):
    mask=occupy(frame.signal_ns.to_numpy(),frame.book_until.to_numpy(),request)
    np.testing.assert_array_equal(np.flatnonzero(mask),independently_occupy(frame,request))
    decisions=frame.loc[request,["origin_id","date","signal_ns"]].assign(policy=policy,admitted=mask[request])
    cols=["origin_id","date","signal_ns","entry_ns","hold_exit_ns","entry_known","hold_cash","book_until",
          "side","scale","family","session_bucket","priority","x_spread","prior_seconds","hour_utc"]
    optional=["hold_reason","entry_bid","entry_ask","symbol","hold_trigger_ns"]
    ledger=frame.loc[mask,cols+[key for key in optional if key in frame]].copy().rename(columns={"hold_cash":"cash"})
    ledger["policy"]=policy
    ledger["observed_balance"]=ledger.cash.fillna(0.).cumsum()
    ledger["exact_balance"]=ledger.observed_balance.where(~ledger.cash.isna().cummax())
    unknown=ledger.cash.isna()
    stats=dict(policy=policy,offers=len(frame),requests=int(request.sum()),queue_blocked=int(request.sum()-len(ledger)),
               admitted=len(ledger),entry_known=int(ledger.entry_known.sum()),unknown_entry=int((~ledger.entry_known).sum()),
               unknown_exit=int((ledger.entry_known & unknown).sum()),unknown=int(unknown.sum()),known=int((~unknown).sum()),
               known_cash=float(ledger.cash.sum()),exact_cash=float(ledger.cash.sum()) if not unknown.any() else None,
               wins=int(ledger.cash.gt(0).sum()),losses=int(ledger.cash.lt(0).sum()),ties=int(ledger.cash.eq(0).sum()),
               gross_profit=float(ledger.cash.clip(lower=0).sum()),gross_loss=float(ledger.cash.clip(upper=0).sum()),
               exact_closed_dd=drawdown(ledger.cash) if not unknown.any() else None)
    daily=[]
    for day in calendar:
        g=ledger[ledger.date.eq(day)]
        n=int(g.cash.isna().sum())
        daily.append(dict(policy=policy,date=day,requests=int(((frame.date==day) & request).sum()),
                          admitted=len(g),entry_known=int(g.entry_known.sum()),unknown=n,known_cash=float(g.cash.sum()),
                          exact_cash=float(g.cash.sum()) if n==0 else None,exact_closed_dd=drawdown(g.cash) if n==0 else None))
    return ledger,decisions,stats,pd.DataFrame(daily)


def day_controls(frame, base_request, prob, mode, count, rng):
    t=frame.signal_ns.to_numpy()
    until=frame.book_until.to_numpy()
    available=frame.entry_known.to_numpy(dtype=bool)
    cash=frame.hold_cash.to_numpy(float)
    hour=frame.hour_utc.to_numpy(int)
    selected=occupy(t,until,base_request)
    group_counts=[(indices, int(base_request[indices].sum())) for indices in frame.groupby(STRATA).indices.values()]
    local_count=int(selected.sum())
    local_filled=int((selected&available).sum())
    measures=np.zeros((count,len(MEASURES)+2))
    hourly=np.zeros((count,24,3))
    requested=np.zeros(len(frame),np.bool_)
    fixed=np.zeros(len(frame),np.bool_)
    flexible=[]
    for ix,k in group_counts:
        if k==len(ix):
            fixed[ix]=True
        elif k:
            flexible.append((ix,k))
    attempts=0
    for k in range(count):
        while True:
            attempts+=1
            if mode=="causal":
                requested[:]=rng.random(len(frame)) < prob
            else:
                requested[:]=fixed
                for ix,amount in flexible:
                    requested[rng.choice(ix, size=amount, replace=False)]=True
            pick=occupy(t,until,requested)
            filled=int((pick & available).sum())
            if mode!="executed" or (pick.sum()==local_count and filled==local_filled):
                break
            if attempts > 2_000_000:
                raise RuntimeError("Rare conditioned day: enumerate its finite permutation support")
        known=pick & np.isfinite(cash)
        missing=pick & ~known
        wins=cash[pick & (cash>0)]
        best=np.sort(wins)[-2:][::-1]
        measures[k,:len(MEASURES)]=[requested.sum(),pick.sum(),filled,known.sum(),missing.sum(),cash[known].sum()]
        measures[k,len(MEASURES):len(MEASURES)+len(best)]=best
        hourly[k,:,0]=np.bincount(hour[pick],minlength=24)
        hourly[k,:,1]=np.bincount(hour[known],weights=cash[known],minlength=24)
        hourly[k,:,2]=np.bincount(hour[missing],minlength=24)
    return measures,hourly,attempts


def run(label, frame, calendar, digest):
    dest=OUT/"accounts"/label
    dest.mkdir(parents=True,exist_ok=True)
    if not calendar:
        (dest/"receipt.json").write_text(json.dumps(dict(label=label,admitted_dates=[],status="NO_VALIDATED_DATES",source=digest),indent=2))
        return
    frame=prepare(frame,calendar)
    strict=label.endswith("_strict")
    filtered=np.asarray(request_flags(frame,strict),dtype=bool)
    flags={"filter":filtered,"mechanic":np.ones(len(frame),dtype=bool),"mechanic_re5":frame.scale.eq(5).to_numpy()}
    ledgers,requests,policies,dailies=[],[],[],[]
    for name,mask in flags.items():
        ledger,eligible,stats,daily=deterministic(frame,mask,name,calendar)
        ledgers.append(ledger); requests.append(eligible); policies.append(stats); dailies.append(daily)
    ledger=pd.concat(ledgers,ignore_index=True)
    req=pd.concat(requests,ignore_index=True)
    daily=pd.concat(dailies,ignore_index=True)
    ledger.to_parquet(dest/"ledger.parquet",index=False)
    req.to_parquet(dest/"requests.parquet",index=False)
    daily.to_csv(dest/"daily.csv",index=False)
    pd.DataFrame(policies).to_csv(dest/"policies.csv",index=False)
    if label=="old_exact":
        old=RESULTS/"poi_contact_decision/entry_plan"
        expected=pd.read_parquet(old/"forward_trades.parquet")
        new=ledger[ledger.policy.eq("filter")]
        np.testing.assert_array_equal(expected.origin_id,new.origin_id)
        np.testing.assert_allclose(expected.cash,new.cash,equal_nan=True)
        old_req=pd.read_parquet(old/"forward_requests.parquet").query("plan!=0")
        np.testing.assert_array_equal(old_req.origin_id,frame.loc[filtered,"origin_id"])
    rates=causal_rates(strict)
    rates.to_csv(dest/"causal_rates.csv",index=False)
    p=frame[STRATA].merge(rates[STRATA+["mean"]],on=STRATA,how="left",sort=False,validate="many_to_one")["mean"].fillna(0).to_numpy()
    null_daily, null_hours, comparisons,draw_totals=[],[],[],[]
    fullset=daily.pivot(index="date",columns="policy",values="unknown").loc[calendar]
    filter_daily=daily[daily.policy.eq("filter")].set_index("date").loc[calendar]
    rngs=np.random.SeedSequence(SEED).spawn(len(CONTROLS))
    receipts=[]
    for name,seed in zip(CONTROLS,rngs,strict=True):
        rng=np.random.default_rng(seed)
        hrs=np.zeros((N_DRAWS,24,3))
        per_date=[]
        for day in calendar:
            ix=np.flatnonzero(frame.date.eq(day))
            vals,h,num=day_controls(frame.iloc[ix],filtered[ix],p[ix],name,N_DRAWS,rng)
            per_date.append(vals)
            hrs+=h
            null_daily.append(pd.DataFrame(vals,columns=MEASURES+["best_gain","second_gain"]).assign(date=day,control=name,draw=np.arange(N_DRAWS)))
            receipts.append(dict(control=name,date=day,draws=N_DRAWS,attempts=num))
        for h in range(24):
            q=hrs[:,h,:]
            null_hours.append(dict(control=name,hour_utc=h,mean_entries=q[:,0].mean(),mean_known_cash=q[:,1].mean(),
                                   q025_cash=np.quantile(q[:,1],.025),q975_cash=np.quantile(q[:,1],.975),mean_unknown=q[:,2].mean()))
        cube=np.stack(per_date,axis=1)
        unknown=cube[:,:,4]
        draws=cube[:,:,5]
        clean=filter_daily.unknown.eq(0).to_numpy() & (unknown.sum(axis=0)==0)
        for sample,valid in [("all_observed",np.ones(len(calendar),bool)),("filter_random_complete",clean),
                             ("all_policies_random_complete",clean & fullset.eq(0).all(axis=1).to_numpy())]:
            value=filter_daily.known_cash.to_numpy()[valid].sum()
            ref=draws[:,valid].sum(axis=1)
            top=np.sort(cube[:,valid,-2:].reshape(N_DRAWS,-1),axis=1)[:,-2:].sum(axis=1)
            draw_totals.append(pd.DataFrame(dict(control=name,sample=sample,draw=np.arange(N_DRAWS),
                                  known_cash=ref,unknown=unknown[:,valid].sum(axis=1),known_cash_without_top2=ref-top)))
            comparisons.append(dict(control=name,sample=sample,dates=int(valid.sum()),days=" ".join(np.array(calendar)[valid]),
                                    filter_cash=value,random_mean=ref.mean(),delta=value-ref.mean(),
                                    q025=np.quantile(ref,.025),q975=np.quantile(ref,.975),
                                    p_ge=(1+np.count_nonzero(ref>=value-1e-8))/(1+N_DRAWS) if valid.any() else None,
                                    mean_admitted=cube[:,valid,1].sum(axis=1).mean(),
                                    mean_filled=cube[:,valid,2].sum(axis=1).mean(),
                                    mean_unknown=unknown[:,valid].sum(axis=1).mean()))
    null=pd.concat(null_daily,ignore_index=True)
    null.to_parquet(dest/"random_daily.parquet",index=False)
    pd.concat(draw_totals,ignore_index=True).to_parquet(dest/"random_draws.parquet",index=False)
    pd.DataFrame(null_hours).to_csv(dest/"random_hours.csv",index=False)
    comparisons=pd.DataFrame(comparisons)
    comparisons.to_csv(dest/"comparisons.csv",index=False)
    (dest/"receipt.json").write_text(json.dumps(dict(label=label,source=digest,dates=calendar,observed_proposals=len(frame),
        draws=N_DRAWS,seed=SEED,sampling=receipts,frequency_strata=STRATA,dates_sampled_independently=True,
        unsupported_dates_omitted=True),indent=2))
    print(label, pd.DataFrame(policies)[["policy","requests","admitted","entry_known","unknown","known_cash"]].to_string(index=False),flush=True)
    print(comparisons[comparisons['sample'].ne("all_policies_random_complete")][["control","sample","dates","random_mean","delta","p_ge"]].round(3).to_string(index=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--source",type=Path)
    parser.add_argument("--dates",nargs="*",help="validated market dates, with even zero-proposal dates")
    args=parser.parse_args()
    if args.label in ["old_exact","old_exact_strict"]:
        f=old_input()
        digest="reconciled with frozen September ledger and original requests"
    else:
        path=args.source or OUT/(args.label.removesuffix("_strict")+".parquet")
        f=pd.read_parquet(path)
        digest=sha256(path.read_bytes()).hexdigest()
    calendar=sorted(f.date.unique()) if args.dates is None else sorted(set(args.dates))
    run(args.label,f,calendar,digest)


if __name__=="__main__":
    main()
