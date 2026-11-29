"""Same-origin campaign accounts, date-paired controls and pre-signal action selection."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.poi_range_ssl.evaluate import marks, schedule
from experiments.poi_route_risk.prepare import CACHE
from experiments.poi_selfcrit_90.scores import day_interval

OUT = Path("research_results/poi_persistence")
PREVIOUS = Path("research_results/poi_range_ssl")
LATERAL = ("reclaim", "acceptance")
LOCAL = ["side", "risk", "spread", "minute", "move", "slow_move", "vwap", "eff", "range300",
         "local", "macro", "contract", "rotation"]
LEARN_FEATURES = LOCAL + ["reclaimed", "stop_loss_r", "seconds_to_fill", "seconds_to_stop", "seconds_to_signal"]
POSTSTOP_FEATURES = ["wall_gap_r","deepest_outside_r","inside_fraction","speed_6s_r","vwap_gap_now_r","spread_now_r"]


def closed_drawdown(values):
    equity = np.r_[0.,np.cumsum(values)]
    return float((np.maximum.accumulate(equity)-equity).max())


def consecutive_losses(values):
    longest = current = 0
    for value in values:
        current = current+1 if value < -1e-8 else 0
        longest = max(current,longest)
    return longest


def choose_at_signal(same, flip, initial, choice, name):
    """Use only the chosen continuation. WAIT releases the slot at the actual public signal."""
    assert same.episode_id.equals(flip.episode_id) and same.episode_id.equals(initial.episode_id)
    public = same.signal.isin(LATERAL)
    out = same.copy()
    opposite = public & (choice==-1)
    out.loc[opposite,:] = flip.loc[opposite,:]
    waiting = public & (choice==0)
    for field in ("pnl","min_mark"):
        out.loc[waiting,field] = initial.loc[waiting,field]
    out.loc[waiting,"exit_ns"] = out.loc[waiting,"decision_ns"]
    for field,value in dict(action="wait", qty=0, entry_ns=-1, entry_px=np.nan, action_side=0,
                            exit_px=np.nan,incremental_pnl=0.,reason="wait_at_signal").items():
        out.loc[waiting,field] = value
    for field,value in dict(requested_qty=0,action_exit_ns=-1,visible_entry_qty=0,visible_exit_qty=0,
                            trigger_px=np.nan,goal_px=np.nan).items():
        if field in out:
            out.loc[waiting,field]=value
    if "planned_loss" in out:
        out.loc[waiting,"planned_loss"]=initial.loc[waiting,"planned_loss"]
    out["rule"] = name
    return out


def feature_frame(same, origins):
    joined = same[["episode_id","side"]].merge(origins,on=["episode_id","side"],how="left",
                                               validate="many_to_one",sort=False)
    assert joined.episode_id.equals(same.episode_id)
    values = joined[LOCAL].copy()
    values["reclaimed"] = same.signal.eq("reclaim").astype(int)
    values["stop_loss_r"] = same.initial_pnl/same.risk
    values["seconds_to_fill"] = (same.fill_ns-same.visit_ns)/1e9
    values["seconds_to_stop"] = (same.initial_end_ns-same.fill_ns)/1e9
    values["seconds_to_signal"] = (same.decision_ns-same.initial_end_ns)/1e9
    available = same.signal.isin(LATERAL)
    assert (values.loc[available,["seconds_to_fill","seconds_to_stop","seconds_to_signal"]]>=0).all().all()
    assert values.loc[available,"minute"].notna().all()
    values[POSTSTOP_FEATURES]=np.nan
    for date,g in same.loc[available].groupby("date"):
        s=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","bid","ask","seg","vw60"])
        times=s.t.to_numpy()
        mid=(s.bid.to_numpy()+s.ask.to_numpy())*.5
        spread=(s.ask-s.bid).to_numpy()
        vwap=s.vw60.to_numpy()
        seg=s.seg.to_numpy()
        for r in g.itertuples():
            j=times.searchsorted(r.decision_ns)
            k=times.searchsorted(r.initial_end_ns,"right")
            recent=times.searchsorted(r.decision_ns-6_000_000_000)
            assert times[j]==r.decision_ns and k<=j and times[k]>r.initial_end_ns
            assert np.all(seg[k:j+1]==seg[j]) and seg[j]>=0
            signed=r.side*(mid[k:j+1]-r.paid)/r.risk
            velocity=r.side*(mid[j]-mid[recent])/r.risk if seg[recent]==seg[j] else np.nan
            values.loc[r.Index,POSTSTOP_FEATURES]=[signed[-1],min(0.,signed.min()),np.mean(signed>=-1e-8),
                             velocity,r.side*(mid[j]-vwap[j])/r.risk,spread[j]/r.risk]
    return values[LEARN_FEATURES+POSTSTOP_FEATURES]


def train_choices(blocks, origins):
    primary = blocks[100]
    same = primary["signal_same_1"]
    matrices = {latency:feature_frame(arms["signal_same_1"],origins) for latency,arms in blocks.items()}
    features=[]
    for latency,arms in blocks.items():
        src=arms["signal_same_1"]
        ix=src.signal.isin(LATERAL)
        features.append(pd.concat([src.loc[ix,["episode_id","date","latency_ms","decision_ns","signal"]],
                                   matrices[latency].loc[ix]],axis=1))
    pd.concat(features,ignore_index=True).to_parquet(OUT/"features_at_signal.parquet",index=False)
    x = matrices[100]
    all_choices, diagnostics, predictions = {}, [], []
    # April warms up the continuation estimator. Its first out-of-time estimates are for May.
    for latency, arms in blocks.items():
        n = len(arms["one_shot"])
        all_choices[latency] = {k:np.zeros(n,int) for k in ("learned_1","setup_model_1","state_value_1")}
    for train_end, valid_end in (("2026-05-01","2026-06-01"),("2026-06-01","9999")):
        frozen = {}
        for direction, name in ((1,"signal_same_1"),(-1,"signal_flip_1")):
            frame = primary[name]
            y = frame.incremental_pnl / frame.risk
            known = (frame.date<train_end) & frame.signal.isin(LATERAL) & y.notna()
            assert known.sum()>=32
            models={}
            for key,cols in (("learned_1",list(x.columns)),("setup_model_1",LEARN_FEATURES)):
                model = HistGradientBoostingRegressor(max_iter=16,max_leaf_nodes=4,
                            min_samples_leaf=28,l2_regularization=3.,early_stopping=False,random_state=712)
                models[key] = (model.fit(x.loc[known,cols],y.loc[known]),cols)
            prior = y[known].mean()
            stats = y[known].groupby(same.loc[known,"signal"]).agg(["sum","count"])
            state = ((stats["sum"]+12*prior)/(stats["count"]+12)).to_dict()
            frozen[direction] = (models,state)
            diagnostics.append(dict(train_end_exclusive=train_end,source_rule=name,
                                    known=int(known.sum()),days=frame.loc[known,"date"].nunique(),mean_r=prior))
        for latency,arms in blocks.items():
            base = arms["signal_same_1"]
            available = base.signal.isin(LATERAL) & base.date.ge(train_end) & base.date.lt(valid_end)
            features = matrices[latency].loc[available]
            rows = base.loc[available,["date","latency_ms","episode_id","signal","decision_ns"]].copy()
            for arm in ("learned_1","setup_model_1","state_value_1"):
                values = {}
                for direction,(models,state) in frozen.items():
                    if arm=="state_value_1":
                        values[direction] = rows.signal.map(state).to_numpy()
                    else:
                        model,cols=models[arm]
                        values[direction] = model.predict(features[cols])
                # Choose a fixed unit only if its conditional incremental value beats staying flat.
                maximum = np.maximum(values[1],values[-1])
                picks = np.where(maximum<=0,0,np.where(values[1]>=values[-1],1,-1))
                all_choices[latency][arm][available] = picks
                predictions.append(rows.assign(rule=arm,score_same_r=values[1],score_flip_r=values[-1],
                                               choice=picks,train_end_exclusive=train_end))
        if train_end=="2026-06-01":
            joblib.dump(dict(estimators=frozen,feature_names=list(x.columns),
                             train_end_exclusive=train_end),OUT/"activity_models.joblib")
    pd.DataFrame(diagnostics).to_csv(OUT/"learning.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/"score_at_signal.parquet",index=False)
    return all_choices


def conditional(frame, scope):
    """Counterfactual campaign opportunities, before account overlap, on the same initial paths."""
    eligible = frame[frame.eligible]
    rows=[]
    for signal, g in eligible.groupby("signal"):
        executed = g[(g.qty>0) & g.incremental_pnl.notna() & (g.entry_ns>=0)]
        prior_lost = executed[executed.initial_pnl < -1e-8]
        rows.append(dict(scope=scope,signal=signal,onsets=len(g),known=g.pnl.notna().sum(),
                         unknown=g.pnl.isna().sum(),extra_executed=len(executed),
                         extra_units=executed.qty.sum(),retries=executed.action.eq("retry").sum(),
                         flips=executed.action.eq("flip").sum(),adds=executed.action.eq("add").sum(),
                         mean_extra=executed.incremental_pnl.mean(),
                         mean_extra_r=(executed.incremental_pnl/executed.risk).mean(),
                         mean_extra_per_unit=(executed.incremental_pnl/executed.qty).mean(),
                         cash_delta=executed.incremental_pnl.sum(),
                         positive_extra_sum=executed.incremental_pnl.clip(lower=0).sum(),
                         negative_extra_sum=executed.incremental_pnl.clip(upper=0).sum(),
                         worst_extra=executed.incremental_pnl.min(),
                         profitable_extra=executed.incremental_pnl.gt(0).sum(),loss_series=len(prior_lost),
                         recovered=prior_lost.pnl.ge(-1e-8).sum(),worse_loss=(prior_lost.incremental_pnl<0).sum()))
    return rows


def account(frame, choose):
    status,cash = marks(frame,choose)
    submitted = np.isin(status,[1,3])
    fills = (status==1) & frame.fill_ns.ge(0).to_numpy()
    unknown = status==3
    complete = ~frame.date.isin(frame.loc[unknown,"date"].unique()).to_numpy()
    trading = frame[fills]
    closed_pnls = cash[fills & complete]
    extra = trading[(trading.qty>0)&(trading.entry_ns>=0)]
    tail = np.sort(trading.pnl.to_numpy())[:int(np.ceil(.05*len(trading)))]
    stats=dict(onsets=len(frame),days=frame.date.nunique(),eligible=frame.eligible.sum(),
               submitted=int(submitted.sum()),closed_filled=len(trading),overlap=int((status==2).sum()),
               unknown=int(unknown.sum()),frozen=int((status==4).sum()),known_total=np.nansum(cash),
               complete_days=frame.loc[complete,"date"].nunique(),complete_cash=cash[complete].sum(),
               complete_closed_dd=closed_drawdown(closed_pnls),complete_loss_streak=consecutive_losses(closed_pnls),
               worst_campaign=trading.pnl.min(),tail5_mean=tail.mean() if len(tail) else np.nan,
               equity_mark_min=trading.min_mark.min(),closed_loss_gt_budget=(trading.pnl< -trading.budget-1e-8).sum(),
               marked_loss_gt_budget=(trading.min_mark< -trading.budget-1e-8).sum(),
               extra_executed=len(extra),extra_units=extra.qty.sum(),positive_campaigns=trading.pnl.gt(0).sum(),
               extra_cash=extra.incremental_pnl.sum(),first_loss_with_extra=extra.initial_pnl.lt(0).sum(),
               first_loss_deepened=((extra.initial_pnl<0)&(extra.incremental_pnl<0)).sum(),
               extra_gains=extra.incremental_pnl.clip(lower=0).sum(),
               extra_losses=extra.incremental_pnl.clip(upper=0).sum(),
               recovered=((extra.initial_pnl<0)&(extra.pnl>=-1e-8)).sum())
    return stats,pd.DataFrame(dict(date=frame.date,episode_id=frame.episode_id,visit_ns=frame.visit_ns,
                                  status=status,cash=cash,complete=complete))


def differences(a,b):
    assert a.episode_id.equals(b.episode_id)
    complete = a.complete & b.complete
    diff = (a.cash-b.cash)[complete]
    lo,hi = day_interval(diff,a.loc[complete,"date"])
    return dict(common_days=a.loc[complete,"date"].nunique(),common_onsets=complete.sum(),
                delta=diff.sum(),per_onset=diff.mean(),lo=lo,hi=hi)


def permutation(arms, selection, gate, dates):
    """Keep counts of WAIT, retry and flip per day and observed state. Replay one capital slot."""
    frames = {0:choose_at_signal(arms["signal_same_1"],arms["signal_flip_1"],arms["one_shot"],
                                np.zeros(len(selection),int),"wait"),
              1:arms["signal_same_1"], -1:arms["signal_flip_1"]}
    primary=frames[1].loc[dates].reset_index(drop=True)
    selected=selection[dates].copy()
    gated=gate[dates]
    groups=[g.index.to_numpy() for _,g in primary[gated & primary.signal.isin(LATERAL)].groupby(["date","signal"])]
    ends=np.array([frames[k].loc[dates,"exit_ns"].to_numpy() for k in (-1,0,1)])
    cash=np.array([frames[k].loc[dates,"pnl"].to_numpy() for k in (-1,0,1)])
    ix=np.arange(len(primary))
    day_codes=pd.factorize(primary.date)[0]
    # The complete-day null also excludes arrival/exit uncertainty for *every*
    # available alternative, even if that alternative is not selected by the learner.
    unsafe=gated & ~np.isfinite(cash).all(axis=0)
    safe=~primary.date.isin(primary.loc[unsafe,"date"]).to_numpy()
    def replay(decisions):
        pnl=cash[decisions+1,ix]
        status=schedule(day_codes,primary.visit_ns.to_numpy(),ends[decisions+1,ix],pnl,gated)
        return pnl[status==1].sum(),(status==3).sum(),pnl[(status==1)&safe].sum()
    actual, unknown, safe_actual=replay(selected)
    rng=np.random.default_rng(1978)
    totals=[]
    unknowns=[]
    safe_totals=[]
    for _ in range(1000):
        random=selected.copy()
        for group in groups:
            random[group]=rng.permutation(selected[group])
        c,u,k=replay(random)
        totals.append(c)
        unknowns.append(u)
        safe_totals.append(k)
    totals=np.array(totals)
    return dict(actual_known=actual,actual_unknown=unknown,median=np.median(totals),lo=np.quantile(totals,.025),
                hi=np.quantile(totals,.975),fraction_at_least=np.mean(totals>=actual-1e-8),
                min_random_unknown=np.min(unknowns),max_random_unknown=np.max(unknowns),
                all_actions_known_days=primary.loc[safe,"date"].nunique(),all_actions_known_cash=safe_actual,
                safe_median=np.median(safe_totals),safe_lo=np.quantile(safe_totals,.025),
                safe_hi=np.quantile(safe_totals,.975),safe_fraction_at_least=np.mean(np.array(safe_totals)>=safe_actual-1e-8))


def signed_pairs(arms, population):
    """Same confirmed time and path, including market rejection or no size as zero when known."""
    rows=[]
    same,flip=arms["signal_same_1"],arms["signal_flip_1"]
    for signal in LATERAL:
        prefix=population & same.signal.eq(signal)
        assert flip.loc[prefix,"decision_ns"].equals(same.loc[prefix,"decision_ns"])
        valid=prefix & same.incremental_pnl.notna() & flip.incremental_pnl.notna()
        a=same.loc[valid,"incremental_pnl"]
        b=flip.loc[valid,"incremental_pnl"]
        dates=same.loc[valid,"date"]
        delta=a-b
        lo,hi=day_interval(delta,dates)
        r=arms["one_shot"].loc[valid,"risk"]
        rows.append(dict(signal=signal,public_count=prefix.sum(),joint_known=valid.sum(),
                         dates=dates.nunique(),same_mean=a.mean(),flip_mean=b.mean(),
                         same_minus_flip=delta.mean(),lo=lo,hi=hi,
                         same_mean_r=(a/r).mean(),flip_mean_r=(b/r).mean(),
                         recovered_same=(same.loc[valid,"pnl"]>=-1e-8).sum(),
                         recovered_flip=(flip.loc[valid,"pnl"]>=-1e-8).sum()))
    return rows


def run():
    src=pd.read_parquet(OUT/"paths.parquet")
    assert not src.duplicated(["episode_id","latency_ms","rule"]).any()
    blocks={}
    for latency, group in src.groupby("latency_ms"):
        group=group.sort_values(["date","visit_ns","episode_id"])
        blocks[latency]={k:g.reset_index(drop=True) for k,g in group.groupby("rule")}
        base=blocks[latency]["one_shot"]
        assert all(base.episode_id.equals(g.episode_id) for g in blocks[latency].values())
    origin=pd.read_parquet(PREVIOUS/"single_paths.parquet",columns=["episode_id",*LOCAL])
    with threadpool_limits(3):
        choices=train_choices(blocks,origin)
    old=pd.read_parquet(PREVIOUS/"ledger.parquet",filters=[("rule","==","ssl"),("latency_ms","==",100)])
    old=old.set_index("episode_id").ssl
    # This is the original early-period threshold, frozen at both latencies.
    first=blocks[100]["one_shot"]
    cutoff=first.loc[first.eligible & first.split.eq("cal"),"episode_id"].map(old).quantile(2/3)
    accounts, paired, conditions, ledger, nulls, sign_tests=[],[],[],[],[],[]
    for latency,arms in blocks.items():
        base=arms["one_shot"]
        assert base.episode_id.map(old).notna().all()
        for name,picks in choices[latency].items():
            arms[name]=choose_at_signal(arms["signal_same_1"],arms["signal_flip_1"],base,picks,name)
        signal=arms["signal_same_1"].signal
        for name,which in (("signal_flat",np.zeros(len(base),int)),
                           ("mirror_1",np.where(signal.eq("reclaim"),-1,1))):
            arms[name]=choose_at_signal(arms["signal_same_1"],arms["signal_flip_1"],base,which,name)
        arms["WAIT"]=base
        for split in ("cal","test"):
            period=base.split.eq(split).to_numpy()
            for cohort,mask in (("all",base.eligible),("previous_ssl",base.eligible & base.episode_id.map(old).ge(cutoff))):
                key=dict(split=split,cohort=cohort,latency_ms=latency)
                sign_tests.extend(dict(**key,**row) for row in signed_pairs(arms,period&mask))
                seen={}
                for name,data in arms.items():
                    d=data.loc[period].reset_index(drop=True)
                    choose=mask.to_numpy()[period] & (name!="WAIT")
                    stats,book=account(d,choose)
                    accounts.append(dict(**key,rule=name,**stats))
                    ledger.append(book.assign(**key,rule=name))
                    seen[name]=book
                    if name!="WAIT":
                        for rec in conditional(d[choose],"raw_opportunities"):
                            conditions.append(dict(**key,rule=name,**rec))
                        for rec in conditional(d[book.status.eq(1)],"known_account"):
                            conditions.append(dict(**key,rule=name,**rec))
                for name,a in seen.items():
                    controls=["one_shot","WAIT"]
                    if name.startswith("semantic") or name=="learned_1":
                        controls+=["signal_same_1","signal_flip_1","signal_flat","mirror_1","state_value_1","setup_model_1"]
                    if name=="semantic_2":
                        controls+=["semantic_1","immediate_same_2"]
                    for control in controls:
                        if control!=name:
                            paired.append(dict(**key,rule=name,control=control,**differences(a,seen[control])))
                if split=="test" and latency==100:
                    nulls.append(dict(**key,**permutation(arms,choices[latency]["learned_1"],mask.to_numpy(),period)))
    pd.DataFrame(accounts).to_csv(OUT/"accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_accounts.csv",index=False)
    pd.DataFrame(conditions).to_csv(OUT/"activity.csv",index=False)
    pd.DataFrame(nulls).to_csv(OUT/"matched_random.csv",index=False)
    pd.DataFrame(sign_tests).to_csv(OUT/"same_clock.csv",index=False)
    pd.concat(ledger,ignore_index=True).to_parquet(OUT/"account_ledger.parquet",index=False)
    print(f"Account comparisons {len(accounts)}; paired controls {len(paired)}; previous SSL cutoff {cutoff:.8f}")


if __name__=="__main__":
    run()
