"""Weekly term selection on the same entries, original side and early reversal exit."""
import json
import numpy as np
import pandas as pd
from ledger import HERE,RUN,OLD,PATHS,NS,experimental_risks
from evaluate import ci,max_dd


def data():
    p=pd.read_parquet(PATHS,columns=["origin_id","entry_ns","flip_ns","net_base","exit_base_ns",
        "net_timer3","exit_timer3_ns","net_reverse5","exit_reverse5_ns","support_end_ns"])
    meta=pd.read_parquet(RUN/"data/meta.parquet")
    d=meta.merge(p,on=["origin_id","entry_ns"],validate="1:1")
    vwap=pd.read_parquet(OLD/"features/features.parquet",columns=["origin_id","o_day_vwap_dist"])
    d=d.merge(vwap,on="origin_id",validate="1:1")
    d["day_side"]=np.select([d.o_day_vwap_dist.gt(0),d.o_day_vwap_dist.le(0)],["favorable","opposed"],default="missing")
    d["base"]=d.scale.astype(int).astype(str)+"/"+d.family.str[-1]
    earlier=d.flip_ns.ge(0)&(d.flip_ns<d.entry_ns+180*NS)
    d["net3"]=np.where(earlier,d.net_base,d.net_timer3)
    d["exit3"]=np.where(earlier,d.exit_base_ns,d.exit_timer3_ns)
    d=d.rename(columns={"net_reverse5":"net5","net_base":"net15","exit_reverse5_ns":"exit5","exit_base_ns":"exit15"})
    common=pd.read_parquet(HERE/"ledger.parquet",columns=["origin_id","week","common"])
    d=d.merge(common,on="origin_id",validate="1:1",how="left")
    risk=pd.read_parquet(RUN/"data/break_calibrated.parquet",columns=["origin_id","p","p_recent"])
    d=d.merge(risk,on="origin_id",how="left",validate="1:1")
    assert d.signal_ns.is_monotonic_increasing and d.origin_id.is_unique
    np.testing.assert_allclose(d.follow,d.net15,equal_nan=True)
    active=d.net15.notna()
    assert d.loc[active,["net3","net5","net15"]].notna().all().all()
    assert (d.loc[active,"exit3"]<=d.loc[active,"exit5"]).all()
    assert (d.loc[active,"exit5"]<=d.loc[active,"exit15"]).all()
    same5=active&(d.exit15<=d.entry_ns+300*NS+NS//10)
    np.testing.assert_allclose(d.loc[same5,"net15"],d.loc[same5,"net5"])
    same3=active&(d.exit15<=d.entry_ns+180*NS+NS//10)
    np.testing.assert_allclose(d.loc[same3,"net15"],d.loc[same3,"net3"])
    return d


def choices(d):
    net=d[["net15","net5","net3"]].to_numpy()
    gain=net-net[:,0,None]
    branch=d.exit_reason.eq("reverse").to_numpy(dtype=int)
    known=np.isfinite(net).all(axis=1)
    ids=np.arange(len(d))
    chosen={}
    estimates=[]
    for variant,arms in [("always15",0),("always5",1),("always3",2)]:
        chosen[variant]=np.full(len(d),arms)
    chosen["oracle_best_clock"]=np.argmax(np.where(np.isfinite(net),net,-np.inf),axis=1)
    neural=experimental_risks(d)
    groups=d.groupby(["scale","family","side"],sort=False).ngroup().to_numpy()
    folds=json.loads((RUN/"data/folds.json").read_text())
    for extra in [False,True]:
        label="with_day_vwap" if extra else "mechanic"
        for risk in ["prior","forecast","recalibrated","true_future",*neural]:
            chosen[label+"_"+risk]=np.zeros(len(d),dtype=int)
        for fold in folds:
            prior=(ids<fold["train_stop"]) & known
            examine=(ids>=fold["test_start_idx"]) & (ids<fold["test_stop"])
            min_now=d.signal_ns.to_numpy()[examine].min()
            assert d.loc[prior,"label_available_ns"].max()<min_now
            global_mean=np.array([gain[prior&(branch==s)].mean(axis=0) for s in [0,1]])
            for g in np.unique(groups[examine]):
                member=groups==g
                hist=prior&member
                old=[hist&(branch==s) for s in [0,1]]
                base_mean=np.array([gain[mask].mean(axis=0) if mask.any() else global_mean[s] for s,mask in enumerate(old)])
                base_rate=(branch[hist].sum()+.5)/(hist.sum()+1.)
                levels=d.loc[examine&member,"day_side"].unique() if extra else ["all"]
                for level in levels:
                    mask=d.day_side.eq(level).to_numpy() if extra else np.ones(len(d),bool)
                    train=hist&mask;test=examine&member&mask
                    means=base_mean.copy()
                    rate=base_rate
                    if extra:
                        rate=(branch[train].sum()+30*base_rate)/(train.sum()+30.)
                        for s in [0,1]:
                            branch_mask=train&(branch==s)
                            means[s]=(gain[branch_mask].sum(axis=0)+30*base_mean[s])/(branch_mask.sum()+30.)
                    estimates.append(dict(variant=label,week=fold["test_start"],base=int(g),day_side=level,
                        train=int(train.sum()),test=int(test.sum()),prior_risk=rate,timer5=means[0,1],
                        timer3=means[0,2],reverse5=means[1,1],reverse3=means[1,2]))
                    sources=[("prior",np.full(test.sum(),rate)),("forecast",d.p.to_numpy()[test]),
                                     ("recalibrated",d.p_recent.to_numpy()[test]),
                                     ("true_future",np.where(known[test],branch[test],rate))]
                    sources.extend((family,values[test]) for family,values in neural.items())
                    for name,prob in sources:
                        if not np.isfinite(prob).all():raise ValueError(name+" risk unavailable")
                        values=(1-prob[:,None])*means[0]+prob[:,None]*means[1]
                        chosen[label+"_"+name][test]=values.argmax(axis=1)
    pd.DataFrame(estimates).to_csv(HERE/"clock_training_means.csv",index=False)
    return chosen


def summarize(d,decisions):
    outputs=[];per_week=[];selection=[]
    for acct,sub in [("common",d[d.common.eq(True)]),*d[d.fold_id.ge(0)].groupby("base",sort=True)]:
        net=sub[["net15","net5","net3"]].to_numpy()
        times=sub[["exit15","exit5","exit3"]].to_numpy()
        true_clock=np.array([15,5,3])
        base=net[:,0]
        pair=np.isfinite(base)
        strata=sub[pair].groupby(["date","session_bucket","base","side"],sort=True).ngroup().to_numpy()
        idx=np.arange(len(sub))
        weeks=sub.week.to_numpy()
        for name,arms in decisions.items():
            arm=arms[sub.index]
            cash=net[idx,arm]
            known=np.isfinite(cash)
            assert known[pair].all()
            pay=cash[pair]
            delta=pay-base[pair]
            end=times[idx,arm]
            expected=np.zeros(pair.sum())
            count=np.bincount(strata)
            for k in range(3):
                n=np.bincount(strata,weights=(arm[pair]==k))
                expected+=net[pair,k]*(n[strata]/count[strata])
            stats=[]
            for w in np.unique(weeks):
                sel=weeks==w;pa=sel[pair]
                stats.append(dict(account=acct,policy=name,week=w,slots=sel.sum(),known=pa.sum(),
                      sum_known=np.nansum(cash[sel]),net_pair=pay[pa].sum(),delta=delta[pa].sum(),
                      matched_expected=expected[pa].sum(),delta_random=(pay[pa]-expected[pa]).sum()))
            per_week.extend(stats)
            weekly=np.array([a["delta"] for a in stats]);weekly_cash=np.array([a["net_pair"] for a in stats])
            lo,hi=ci(weekly)
            rng_lo,rng_hi=ci(np.array([a["delta_random"] for a in stats]))
            priced=(end[pair]!=times[pair,0])
            outputs.append(dict(account=acct,policy=name,slots=len(sub),known=int(known.sum()),unknown=int((~known).sum()),
                paired=pair.sum(),standalone_net=np.nansum(cash),net=pay.sum(),orig=base[pair].sum(),
                delta=delta.sum(),delta_lo=lo,delta_hi=hi,delta_vs_random=(pay-expected).sum(),
                random_delta_lo=rng_lo,random_delta_hi=rng_hi,
                n3=(arm==2).sum(),n5=(arm==1).sum(),n15=(arm==0).sum(),actual_clock_changes=priced.sum(),
                actual_money_changes=(np.abs(delta)>1e-6).sum(),
                positive_weeks=(weekly_cash>0).sum(),better_weeks=(weekly>0).sum(),weeks=len(weekly),
                ex_best_uplift_week=delta.sum()-weekly.max(),max_drawdown=max_dd(pay),
                loser_uplift=delta[base[pair]<0].sum(),winner_uplift=delta[base[pair]>0].sum()))
            if acct=="common":
                selection.append(pd.DataFrame(dict(origin_id=sub.origin_id,policy=name,week=weeks,selected_minutes=true_clock[arm],
                                              net=cash,base_net=base,exit_chosen_ns=end)))
    pd.DataFrame(outputs).to_csv(HERE/"clock_results.csv",index=False)
    pd.DataFrame(per_week).to_csv(HERE/"clock_weeks.csv",index=False)
    common=pd.concat(selection,ignore_index=True)
    common.to_parquet(HERE/"clock_decisions.parquet",index=False)
    levels=d[["origin_id","scale","x_spread"]]
    spread=common.merge(levels,on="origin_id",validate="m:1")
    spread["quarter_or_less"]=spread.x_spread<=spread.scale/4
    paired=spread[spread.base_net.notna()&spread.net.notna()]
    paired.groupby(["policy","quarter_or_less"]).agg(known=("origin_id","size"),
        native_net=("net","sum"),base_net=("base_net","sum")).to_csv(HERE/"clock_spread_ceiling.csv")


def free_clock(d,decisions):
    stream=d[d.fold_id.ge(0)].copy()
    stream["priority"]=stream.base.map({"5/3":0,"5/2":1,"2/3":2,"2/2":3})
    assert stream.priority.notna().all()
    stream=stream.sort_values(["signal_ns","priority","origin_id"],kind="stable")
    net=stream[["net15","net5","net3"]].to_numpy()
    times=stream[["exit15","exit5","exit3"]].to_numpy()
    clocks=stream.signal_ns.to_numpy()
    calendar=sorted(stream.week.unique())
    idx=np.arange(len(stream));weeks=stream.week.to_numpy()
    nodes={};records=[];aggregates=[]
    for label,options in decisions.items():
        plan=options[stream.index]
        cash=net[idx,plan];end=times[idx,plan]
        occupied=-1;used=np.zeros(len(stream),bool)
        for k,signal in enumerate(clocks):
            if signal<occupied:continue
            used[k]=True
            duration=[900,300,180][plan[k]]
            occupied=end[k] if end[k]>=0 else signal+(duration+1)*NS
        if label=="always15":
            np.testing.assert_array_equal(used,stream.common.eq(True))
        known=np.isfinite(cash)
        values=np.where(used & known,cash,0.)
        positions=np.where(used & known,1,0)
        summed=np.array([values[weeks==w].sum() for w in calendar])
        nodes[label]=summed
        for w,amount in zip(calendar,summed):
            wh=weeks==w
            records.append(dict(policy=label,week=w,requested=int((used & wh).sum()),
                  known=int((positions[wh]).sum()),unknown=int((used & wh & ~known).sum()),net=amount))
        aggregates.append(dict(policy=label,offered=len(stream),admitted=used.sum(),
            known=positions.sum(),unknown=int((used&~known).sum()),net=values.sum(),
            positive_weeks=(summed>0).sum(),drawdown_on_known=max_dd(values),
            add_slots_over_reserved=int((used&~stream.common.eq(True).to_numpy()).sum()),
            removed_vs_reserved=int((~used&stream.common.eq(True).to_numpy()).sum())))
    for row in aggregates:
        diff=nodes[row["policy"]]-nodes["always15"]
        row["calendar_vs_base"]=diff.sum()
        row["calendar_diff_lo"],row["calendar_diff_hi"]=ci(diff)
        row["calendar_better_weeks"]=(diff>1e-7).sum()
    pd.DataFrame(aggregates).to_csv(HERE/"clock_capital.csv",index=False)
    pd.DataFrame(records).to_csv(HERE/"clock_capital_weeks.csv",index=False)


if __name__=="__main__":
    study=data()
    policies=choices(study)
    summarize(study,policies)
    free_clock(study,policies)
    print("Verified early clocks and evaluated",len(policies),"frozen plans on common and each of four fixed streams.")
