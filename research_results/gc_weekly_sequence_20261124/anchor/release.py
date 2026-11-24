"""Allow skipped confidence signals to release the common account, then repeat matched nulls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from numba import njit

HERE=Path(__file__).resolve().parent; RUN=HERE.parent


@njit
def queue(signal,exit_ns,requested):
    selected=np.zeros(len(signal),np.bool_);free=-1
    for i in range(len(signal)):
        if requested[i]!=0 and signal[i]>=free:
            selected[i]=True
            free=exit_ns[i] if exit_ns[i]>=0 else signal[i]+901_000_000_000
    return selected


@njit
def nulls(sig,exit_ns,f,inv,req,permutation,bounds,week,nweeks,draws):
    np.random.seed(24117)
    cash=np.zeros((draws,nweeks));entries=np.zeros(draws,np.int64)
    for k in range(draws):
        acts=req.copy()
        for j in range(len(bounds)-1):
            l,r=bounds[j],bounds[j+1]
            for t in range(r-1,l,-1):
                other=np.random.randint(l,t+1);a,b=permutation[t],permutation[other]
                acts[a],acts[b]=acts[b],acts[a]
        chosen=queue(sig,exit_ns,acts)
        for n in range(len(chosen)):
            if chosen[n]:
                entries[k]+=1
                amount=f[n] if acts[n]==1 else inv[n]
                if np.isfinite(amount):cash[k,week[n]]+=amount
    return cash,entries


def main():
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    native=ledger[["signal_ns","exit_ns","follow","opp","common"]]
    t=native.signal_ns.to_numpy();e=native.exit_ns.to_numpy()
    np.testing.assert_array_equal(queue(t,e,np.ones(len(t),int)),native.common)
    key=ledger.groupby(["date","base","session_bucket","side"],sort=True).ngroup().to_numpy()
    order=np.argsort(key,kind="stable");bounds=np.r_[0,np.flatnonzero(np.diff(key[order]))+1,len(key)]
    weeks=pd.Categorical(ledger.week,ordered=True)
    all_old=pd.read_parquet(RUN/"race/predictions.parquet");new=pd.read_parquet(HERE/"predictions.parquet")
    old=all_old[all_old.variant.isin(["race_prior","race_tree"])].copy()
    old["variant"]=old.variant.map({"race_prior":"fill_prior","race_tree":"fill_race"})
    new=new[new.variant.isin(["signal_postfill_race","signal_full_race","signal_postfill_prior"])]
    p=pd.concat([old,new],ignore_index=True)
    result=[];detail=[]
    for variant,g in p.groupby("variant"):
        probs=g.set_index("origin_id").loc[ledger.origin_id].p_follow.to_numpy()
        requested=np.select([probs>=.55,probs<=.45],[1,-1],default=0).astype(np.int8)
        active=queue(t,e,requested);reserved=(requested!=0)&native.common.to_numpy()
        model=np.where(requested==1,native.follow,native.opp)
        ctrl,ct=nulls(t,e,native.follow.to_numpy(),native.opp.to_numpy(),requested,order,bounds,
                      weeks.codes.astype(np.int64),len(weeks.categories),600)
        for name,which in [("reserved",reserved),("reactivated",active)]:
            filled=which&np.isfinite(model)
            realised=np.where(filled,model,0.);equity=np.r_[0.,np.cumsum(realised)]
            by=pd.Series(realised).groupby(ledger.week).sum()
            null=ctrl.sum(axis=1)
            result.append(dict(variant=variant,clock=name,offers=len(ledger),requested=(requested!=0).sum(),
                submitted=which.sum(),known=filled.sum(),unknown=(which&~filled).sum(),net=realised.sum(),
                mean=realised.sum()/filled.sum(),gross_win=np.maximum(realised,0).sum(),gross_loss=-np.minimum(realised,0).sum(),
                max_dd=np.max(np.maximum.accumulate(equity)-equity),positive_weeks=by.gt(0).sum(),weeks=len(by),
                net_without_best=by.sum()-by.max(),null_net=(null.mean() if name=="reactivated" else np.nan),
                above_null=(realised.sum()-null.mean() if name=="reactivated" else np.nan),
                null_p_ge=((1+(null>=realised.sum()).sum())/(1+len(null)) if name=="reactivated" else np.nan),
                null_entries=(ct.mean() if name=="reactivated" else np.nan)))
            for i,w in enumerate(weeks.categories):
                h=(ledger.week==w).to_numpy()&which
                detail.append(dict(variant=variant,clock=name,week=w,submitted=h.sum(),
                    known=(h&filled).sum(),net=realised[h].sum(),null=(ctrl[:,i].mean() if name=="reactivated" else np.nan)))
    frame=pd.DataFrame(result);frame.to_csv(HERE/"released_account.csv",index=False)
    pd.DataFrame(detail).to_csv(HERE/"released_weeks.csv",index=False)
    (HERE/"released_checks.json").write_text(json.dumps(dict(all_common_baseline_exact=True,shuffle_draws=600,
       source_candidates=len(ledger),eligible="four previously fixed family streams, a zero consumes no time"),indent=2),encoding="utf-8")
    print(frame[["variant","clock","known","net","null_net","above_null","null_p_ge"]].round(2).to_string(index=False))


if __name__=="__main__":main()
