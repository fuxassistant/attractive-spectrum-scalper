import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import brier_score_loss, roc_auc_score

from .build import OUT, KEY
from .learn import PAIR, label8, read, split
from .paths import ARMS, LAT, NS
from experiments.small_take_player.context import main_hours

LATE=("archive","sep_early","sep_late")
RNG=72411


def describe_profiles(f,o):
    timing=KEY+["part","symbol","signal_ns","entry_ns","side"]
    labels=o[o.horizon.isin(["90m","clock"])].merge(f[timing],on=KEY,validate="many_to_one")
    labels["success8"]=label8(labels)
    labels["opposite_hit8"]=labels.merge(labels[PAIR+["relative","horizon","hit8_ns"]].assign(
        relative=lambda x:-x.relative),on=KEY+["horizon"],validate="one_to_one",suffixes=("","_other")).hit8_ns_other
    complete=labels.status.isin(["complete","time_cap","session_cap"])
    own=labels.hit8_ns.gt(0)
    other=labels.opposite_hit8.gt(0)
    labels["outcome"]=np.select([own&other,~complete,own&labels.pre8_risk.lt(4),own,other,
                                 labels.hit1_ns.gt(0)&labels.pre1_risk.lt(1),labels.hit1_ns.gt(0)],
                                ["both8","unknown","large_under4","large_deep","opposite8","small_clean","small_deep"],
                                default="neither1")
    labels["minutes8"]=(labels.hit8_ns-labels.entry_ns).where(own)/NS/60
    labels.to_parquet(OUT/"opening_profiles.parquet",index=False,compression="zstd")
    labels.groupby(["part","bank","relative","horizon","outcome"]).size().rename("n").to_csv(OUT/"outcomes.csv")
    a=labels[labels.horizon=="90m"][KEY+["mfe","hit8_ns","status"]].rename(columns=lambda k:k+"90" if k not in KEY else k)
    early=o[o.horizon.str.startswith("r")].merge(a,on=KEY).merge(f[timing],on=KEY)
    early["at8"]=early.hit8_ns.gt(0)
    early["later8"]=~early.at8 & early.hit8_ns90.gt(0)
    early["extend2"]=early.mfe90.ge(early.mfe+2-1e-8)
    early["gain_now"]=early["last"].gt(0)
    early["minutes"]=early.seconds/60
    observed=early.status.eq("complete") & early.status90.isin(["complete","session_cap"])
    raw=early.assign(post_compare_supported=observed)
    for field in ("later8","extend2"):
        raw[field]=raw[field].astype("boolean").where(observed)
    raw.to_parquet(OUT/"brick_profiles.parquet",index=False,compression="zstd")
    rows=[]
    for (part,bank,rel,h),g in early.groupby(["part","bank","relative","horizon"]):
        done=g.status.eq("complete")
        valid=g[done & g.status90.isin(["complete","session_cap"])]
        positive=valid[valid.gain_now]
        adverse=valid[~valid.gain_now]
        rows.append(dict(part=part,bank=bank,relative=rel,horizon=h,n=len(g),printed=done.sum(),
                         gap=g.status.eq("support_gap").sum(),median_minutes=g.loc[done,"minutes"].median(),
                         compared=len(valid),by_checkpoint=valid.at8.mean(),new8_after=valid.later8.mean(),
                         further2=valid.extend2.mean(),positive_n=len(positive),nonpositive_n=len(adverse),
                         later8_when_positive=positive.loc[~positive.at8,"later8"].mean(),
                         later8_when_nonpositive=adverse.loc[~adverse.at8,"later8"].mean(),
                         median_mfe=valid.mfe.median(),median_mae=valid.mae.median()))
    pd.DataFrame(rows).to_csv(OUT/"brick_horizons.csv",index=False)
    known=labels[complete].copy()
    risk=[]
    for keys,g in known.groupby(["part","bank","relative","horizon"]):
        for target in (1,4,8):
            hit=g[f"hit{target}_ns"].gt(0)
            v=g.loc[hit,f"pre{target}_risk"]
            risk.append(dict(zip(["part","bank","relative","horizon"],keys),target=target,
                             n=len(g),hit=int(hit.sum()),rate=hit.mean(),risk_median=v.median(),
                             risk_q75=v.quantile(.75),risk_q90=v.quantile(.90),
                             dd_q90=g.loc[hit,f"pre{target}_dd"].quantile(.90),
                             minutes_median=((g.loc[hit,f"hit{target}_ns"]-g.loc[hit,"entry_ns"])/NS/60).median(),
                             **{f"r{i}":(hit&g[f"pre{target}_risk"].lt(i)).mean() for i in (1,2,4,8)}))
    pd.DataFrame(risk).to_csv(OUT/"risk_to_touch.csv",index=False)
    return labels


def day_ci(values, fn=np.mean):
    vals=np.asarray(values,dtype=float)
    if len(vals)<2:
        return np.nan,np.nan
    rng=np.random.default_rng(RNG)
    return tuple(np.quantile(fn(rng.choice(vals,(4000,len(vals)),replace=True),axis=1),[.025,.975]))


def discrimination(f,labels,dest=OUT):
    u=f.merge(labels[labels.horizon.eq("90m")][KEY+["success8"]],on=KEY,validate="one_to_one")
    u=u[u.eligible]
    rows=[]; bins=[]
    for part,g in [*u.groupby("part"),("all_evaluation",u[u.part.isin(LATE)])]:
        for model in ("geometry","tape","full"):
            v=g[g.success8.notna()]
            pair=v.pivot(index=PAIR,columns="relative",values="success8").dropna()
            exclusive=pair[pair[1]!=pair[-1]].reset_index()
            pred=v[v.relative.eq(v["best_"+model])]
            coupled=exclusive.merge(pred,on=PAIR)
            p="p_"+model
            acc=coupled.success8.mean()
            votes=coupled.groupby("day").success8.agg(["sum","size"]).to_numpy()
            rng=np.random.default_rng(RNG)
            drawn=votes[rng.integers(0,len(votes),(4000,len(votes)))].sum(axis=1)
            accuracy_low,accuracy_high=np.quantile(drawn[:,0]/drawn[:,1],[.025,.975])
            dayvotes=coupled.assign(diff=coupled.success8-coupled[1]).groupby("day")["diff"].mean()
            low,high=day_ci(dayvotes)
            rows.append(dict(part=part,model=model,sides=len(v),base=v.success8.mean(),
                             auc=roc_auc_score(v.success8,v[p]),brier=brier_score_loss(v.success8,v[p]),
                             pair_known=len(pair),only_one=len(coupled),direction_accuracy=acc,
                             direction_wins=int(coupled.success8.sum()),accuracy_ci_low=accuracy_low,accuracy_ci_high=accuracy_high,
                             mechanics_accuracy=coupled[1].mean(),day_diff_low=low,day_diff_high=high,
                             selected_clean_rate=pred.loc[pred["request_"+model],"success8"].mean()))
            if model=="full":
                train=u[(u.part=="fit")&u.success8.notna()]
                edges=np.r_[-np.inf,train[p].quantile([.2,.4,.6,.8]),np.inf]
                for band,b in v.groupby(pd.cut(v[p],edges,labels=False),observed=True):
                    bins.append(dict(part=part,bin=band+1,n=len(b),pred=b[p].mean(),observed=b.success8.mean()))
    pd.DataFrame(rows).to_csv(dest/"discrimination.csv",index=False)
    pd.DataFrame(bins).to_csv(dest/"calibration.csv",index=False)


@njit(cache=True)
def walk(signals,requests,ends,cash,cap):
    occupied=-1
    chosen=np.zeros(len(signals),np.bool_)
    net=0.; unknown=0
    for i in range(len(signals)):
        r=requests[i]
        if r<0 or signals[i]<occupied:
            continue
        chosen[i]=True
        end=ends[i,r]
        if end>=0:
            net+=cash[i,r]
            occupied=end
        else:
            unknown+=1
            occupied=min(signals[i]+5400*NS+2*LAT,cap)
    return chosen,net,unknown


def summary(g):
    v=g.cash.dropna()
    balance=peak=dd=0.
    for row in g.itertuples():
        if not np.isfinite(row.cash):
            peak=balance=0.
            continue
        dd=max(dd,row.dd,peak-(balance+row.low))
        peak=max(peak,balance+row.high)
        balance+=row.cash
    return dict(n=len(g),unknown=len(g)-len(v),net_known=v.sum(),wins=(v>0).mean(),
                avg_win=v[v>0].mean(),avg_loss=v[v<0].mean(),worst=v.min(),best=v.max(),
                without_best2=v.sum()-v.nlargest(2).sum(),dd_observed=dd)


def replay(f,arms,dest=OUT):
    rng=np.random.default_rng(RNG)
    trades=[]; daily=[]; random=[]; matched=[]
    for day,dayf in f[f.part.isin(LATE)].groupby("day"):
        left=dayf[dayf.relative.eq(1)].sort_values(["signal_ns","priority","bank","id"]).reset_index(drop=True)
        right=left[PAIR].merge(dayf[dayf.relative.eq(-1)],on=PAIR,validate="one_to_one")
        eligible=left.eligible.to_numpy()
        ts=left.signal_ns.to_numpy()
        part=left.part.iat[0]
        cap=main_hours(day)[1]
        pay=arms[arms.day==day]
        req={model:np.where(left["request_"+model],0,np.where(right["request_"+model],1,-1)).astype(np.int64)
             for model in ("full","tape","geometry")}
        req["mechanic"]=np.where(eligible,0,-1)
        req["opposite"]=np.where(eligible,1,-1)
        req["mechanic_at_requests"]=np.where(req["full"]>=0,0,-1)
        req["opposite_at_requests"]=np.where(req["full"]>=0,1,-1)
        for rival in ("geometry","tape"):
            req[rival+"_at_requests"]=np.where(req["full"]>=0,(left["best_"+rival]==-1).astype(int),-1)
        req["side_always"]=np.where(eligible,(left.best_full==-1).astype(int),-1)
        req["WAIT"]=np.full(len(left),-1,dtype=int)
        groups=[np.asarray(idx) for idx in left[eligible].groupby(
            ["bank","scale","family3",left.hour.floordiv(3)]).groups.values()]
        for arm in ARMS:
            tp=pay[pay.arm.eq(arm)]
            pairs=[block.merge(tp,on=KEY,validate="one_to_one") for block in (left,right)]
            ends=np.column_stack([g.end_ns for g in pairs])
            cash=np.column_stack([g.cash for g in pairs])
            for method,request in req.items():
                if arm!="trail4" and method not in ("full","mechanic"):
                    continue
                picked,net,unknown=walk(ts,request,ends,cash,cap)
                daily.append(dict(day=day,part=part,policy=method,arm=arm,n=picked.sum(),
                                  requests=(request>=0).sum(),net_known=net,unknown=unknown))
                for j in np.flatnonzero(picked):
                    r=pairs[request[j]].iloc[j]
                    trades.append(dict(day=day,part=part,policy=method,arm=arm,bank=r.bank,id=r.id,
                                       side=r.side,relative=r.relative,signal_ns=r.signal_ns,end_ns=r.end_ns,
                                       hour=int(r.hour),cash=r.cash,low=r.low,high=r.high,dd=r.dd,reason=r.reason_y))
                    if method=="full" and arm=="trail4":
                        matched.append(dict(day=day,part=part,bank=r.bank,id=r.id,selected=r.cash,
                                            mechanical=cash[j,0],coin_mean=np.mean(cash[j]),other=cash[j,1-request[j]],
                                            geometry=cash[j,req["geometry_at_requests"][j]],
                                            tape=cash[j,req["tape_at_requests"][j]]))
            if arm=="trail4":
                for rep in range(500):
                    for mode in ("shuffled","coin_on_requests"):
                        request=req["full"].copy()
                        if mode=="shuffled":
                            for group in groups:
                                request[group]=req["full"][rng.permutation(group)]
                        else:
                            mask=request>=0
                            request[mask]=rng.integers(0,2,mask.sum())
                        picked,net,unknown=walk(ts,request,ends,cash,cap)
                        random.append(dict(rep=rep,day=day,part=part,control=mode,n=picked.sum(),net_known=net,unknown=unknown))
    trades=pd.DataFrame(trades); daily=pd.DataFrame(daily); random=pd.DataFrame(random)
    trades.to_parquet(dest/"ledger.parquet",index=False)
    daily.to_csv(dest/"daily.csv",index=False)
    random.to_parquet(dest/"random_daily.parquet",index=False)
    pd.DataFrame(matched).to_csv(dest/"same_entries.csv",index=False)
    summaries=[]
    for keys,g in daily.groupby(["part","policy","arm"]):
        part,policy,arm=keys
        t=trades[(trades.part==part)&(trades.policy==policy)&(trades.arm==arm)]
        complete=g[g.unknown==0]
        summaries.append(dict(part=part,policy=policy,arm=arm,days=len(g),full_days=len(complete),
                              full_days_net=complete.net_known.sum(),**summary(t)))
    pd.DataFrame(summaries).to_csv(dest/"accounts.csv",index=False)
    trades.groupby(["part","policy","arm","hour"]).cash.agg(["size","count","sum"]).to_csv(dest/"hours_utc.csv")
    controls=random.groupby(["part","control","rep"]).agg(net=("net_known","sum"),n=("n","sum"),unknown=("unknown","sum")).reset_index()
    controls.groupby(["part","control"]).agg(n=("n","mean"),unknown=("unknown","mean"),mean=("net","mean"),
            q025=("net",lambda v:v.quantile(.025)),q975=("net",lambda v:v.quantile(.975))).to_csv(dest/"random.csv")
    # Condition the diagnostic random null on the exact daily number of filled slots.
    # A draw uses one matched permutation per day; outcomes are never used to match.
    reference=daily.query("policy=='full' and arm=='trail4'")[["day","n"]]
    exact=random.merge(reference,on=["day","n"],validate="many_to_one")
    exact_rows=[]
    for (part,mode),g in exact.groupby(["part","control"]):
        counts=[]; pools=[]
        for _,v in g.groupby("day"):
            counts.append(len(v));pools.append(v[["net_known","unknown"]].to_numpy())
        totals=sum(pool[rng.integers(0,len(pool),2000)] for pool in pools)
        exact_rows.append(dict(part=part,control=mode,matched_days=len(pools),available_days=reference[
            reference.day.isin(daily.loc[daily.part.eq(part),"day"])].day.nunique(),min_draws=min(counts),
            mean=totals[:,0].mean(),q025=np.quantile(totals[:,0],.025),q975=np.quantile(totals[:,0],.975),
            mean_unknown=totals[:,1].mean()))
    pd.DataFrame(exact_rows).to_csv(dest/"exact_frequency.csv",index=False)
    # Whole-day paired inference, keeping dates intact. An unknown cash disqualifies
    # that day for the given comparison. Report common support explicitly.
    full=daily.query("policy=='full' and arm=='trail4' and unknown==0").set_index("day")
    checks=[]
    for part,g in full.groupby("part"):
        for rival in ("mechanic_at_requests","geometry_at_requests","tape_at_requests","geometry","tape","shuffled","coin_on_requests"):
            if rival in ("shuffled","coin_on_requests"):
                pool=random[(random.control==rival)&(random.unknown==0)]
                base=pool.groupby("day").net_known.mean()
            else:
                base=daily[(daily.policy==rival)&(daily.arm=="trail4")&(daily.unknown==0)].set_index("day").net_known
            delta=(g.net_known-base.reindex(g.index)).dropna()
            lo,hi=day_ci(delta)
            checks.append(dict(part=part,rival=rival,days=len(delta),delta_sum=delta.sum(),
                               mean_day=delta.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(checks).to_csv(dest/"paired_days.csv",index=False)
    return trades


def reactions(f,o,labels,dest=OUT):
    a=f[f.part.isin(LATE)&f.eligible].merge(labels[labels.horizon.eq("90m")][KEY+["success8"]],on=KEY)
    short=o[o.horizon.eq("60s") & o.status.eq("complete")][KEY+["last","mfe"]]
    flip=short.assign(relative=-short.relative).rename(columns={"last":"other_last","mfe":"other_mfe"})
    a=a.merge(short.merge(flip,on=KEY),on=KEY)
    a["signed_move60"]=(a["last"]-a.other_last)/2
    a["stalled60"]=a.mfe.lt(1)&a.other_mfe.lt(1)
    a["hour3"]=(a.hour//3).astype(int)
    a["vol_bin"]=pd.cut(a.range60,[-np.inf,1,2,4,np.inf],labels=False)
    results=[]; matches=[]
    for name,pos,condition in (
        ("break_seen","back",a.back_cross30.eq(1)&a.back_dist.le(2)),
        ("return_seen","back",a.back_retreat30.eq(1)&a.back_dist.le(2)),
        ("trend_into_level","ahead",a.trend180.gt(0)&a.re100_side.eq(1)&a.ahead_dist.le(1))):
        subset=a[condition & a[pos+"_pre30_dwell"].ge(5)&a[pos+"_pre30_visits"].ge(3)].copy()
        subset["hot"]=subset["hot_"+pos]
        subset["dist_bin"]=pd.cut(subset[pos+"_dist"],[0,.5,1,2,4],labels=False)
        for (part,active),g in subset.groupby(["part","hot"]):
            results.append(dict(event=name,part=part,hot=active,n=len(g),days=g.day.nunique(),
                                stall60=g.stalled60.mean(),signed_60=g.signed_move60.mean(),
                                clean8=g.success8.mean(),resolved=g.success8.count()))
        for endpoint in ("success8","stalled60","signed_move60"):
            v=subset.dropna(subset=[endpoint])
            groups=v.groupby(["day","bank","hour3","vol_bin","dist_bin","hot"],observed=True)[endpoint].agg(["mean","size"])
            tab=groups.unstack("hot").dropna()
            if tab.empty or not {0,1}<=set(tab["mean"].columns):
                continue
            weight=tab["size"].min(axis=1)
            delta=tab["mean"][1]-tab["mean"][0]
            daily=pd.DataFrame(dict(diff=weight*delta,weight=weight)).groupby("day").sum()
            dl,dh=day_ci(daily["diff"]/daily.weight)
            matches.append(dict(event=name,target=endpoint,matched_weight=weight.sum(),days=len(daily),
                                hot_minus_cool=(weight*delta).sum()/weight.sum(),
                                equal_day_mean=(daily["diff"]/daily.weight).mean(),ci_day_low=dl,ci_day_high=dh))
    pd.DataFrame(results).to_csv(dest/"reactions.csv",index=False)
    pd.DataFrame(matches).to_csv(dest/"reaction_pairs.csv",index=False)
    if dest!=OUT:
        return
    clocks=read("clock")
    # Coincident clocks refer to a single price observation.
    clocks["part"]=split(clocks.day)
    clocks.to_parquet(OUT/"clock_observations.parquet",index=False)
    v=clocks[clocks.part.isin(LATE)&clocks.valid]
    stats=[]
    for name,g in v.groupby("landmark"):
        tab=g.pivot(index="day",columns="offset_s",values=["range5","dwell","visits","wide","end_displacement"]).dropna(subset=[("range5",0),("range5",-900)])
        if tab.empty:
            continue
        stats.append(dict(landmark=name,paired=len(tab),range5=tab["range5"][0].median(),
                          range5_before=tab["range5"][-900].median(),dwell=tab["dwell"][0].median(),
                          earlier_dwell=tab["dwell"][-900].median(),visits=tab["visits"][0].median(),
                          wide=tab["wide"][0].median(),ends_within_band=(tab["end_displacement"][0].abs()<=.25).mean()))
    pd.DataFrame(stats).to_csv(OUT/"landmarks.csv",index=False)


if __name__=="__main__":
    signals=pd.read_parquet(OUT/"decisions.parquet")
    oracle=read("oracle")
    profiles=describe_profiles(signals,oracle)
    discrimination(signals,profiles)
    reactions(signals,oracle,profiles)
    replay(signals,read("arms"))
