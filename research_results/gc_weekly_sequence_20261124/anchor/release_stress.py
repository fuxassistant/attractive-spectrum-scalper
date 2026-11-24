"""Diagnose the sparse positive account's time controls and local sensitivity; no tuning."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from release import queue,nulls

HERE=Path(__file__).resolve().parent; RUN=HERE.parent


@njit
def cycles(t,e,f,inv,origin,perm,bounds,weeks,nweek,draws):
    np.random.seed(24117);out=np.zeros((draws,nweek));count=np.zeros(draws,np.int64)
    for k in range(draws):
        action=origin.copy()
        for i in range(len(bounds)-1):
            a,b=bounds[i],bounds[i+1]; offset=np.random.randint(b-a)
            for j in range(b-a):action[perm[a+j]]=origin[perm[a+(j+offset)%(b-a)]]
        chosen=queue(t,e,action)
        for j in range(len(t)):
            if chosen[j]:
                count[k]+=1
                net=f[j] if action[j]==1 else inv[j]
                if np.isfinite(net):out[k,weeks[j]]+=net
    return out,count


def intervals(x):
    n=len(x)
    indices=(np.random.default_rng(1103).integers(n,size=(5000,(n+3)//4))[:,:,None]+np.arange(4))%n
    return np.quantile(x[indices.reshape(len(indices),-1)[:,:n]].sum(axis=1),[.025,.975])


def main():
    l=pd.read_parquet(RUN/"evaluation/ledger.parquet").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    p=pd.read_parquet(RUN/"race/predictions.parquet")
    p=p[p.variant=="race_tree"].set_index("origin_id").loc[l.origin_id].p_follow.to_numpy()
    weeks=pd.Categorical(l.week,ordered=True); w=weeks.codes.astype(int);wcount=len(weeks.categories)
    t=l.signal_ns.to_numpy();e=l.exit_ns.to_numpy();f=l.follow.to_numpy();inv=l.opp.to_numpy()
    l["utc_hour"]=pd.to_datetime(l.signal_ns,unit="ns",utc=True).dt.hour
    summary=[]; clocks=[]
    for threshold in [.50,.525,.54,.55,.56,.575,.60]:
        action=np.select([p>=threshold,p<=1.-threshold],[1,-1],default=0).astype(np.int8)
        chosen=queue(t,e,action);cash=np.where(action==1,f,inv)
        known=chosen&np.isfinite(cash); amounts=np.where(known,cash,0.)
        weekly=np.bincount(w,weights=amounts,minlength=wcount)
        abs_lo,abs_hi=intervals(weekly)
        summary.append(dict(threshold=threshold,requested=(action!=0).sum(),submitted=chosen.sum(),
            known=known.sum(),unknown=(chosen&~known).sum(),net=amounts.sum(),
            mean=amounts.sum()/known.sum() if known.sum() else np.nan,
            ci_low=abs_lo,ci_high=abs_hi,minus_best=amounts.sum()-weekly.max(),positive_weeks=(weekly>0).sum()))
        if threshold!=.55: continue
        for resolution,keys in [("session",["date","base","session_bucket","side"]),
                        ("hour",["date","base","session_bucket","side","utc_hour"])]:
            k=l.groupby(keys,sort=True).ngroup().to_numpy(); perm=np.argsort(k,kind="stable")
            bounds=np.r_[0,np.flatnonzero(np.diff(k[perm]))+1,len(k)]
            for method,func in [("permute",nulls),("cycle",cycles)]:
                null,n=func(t,e,f,inv,action,perm,bounds,w,wcount,600)
                distribution=null.sum(axis=1); expected=null.mean(axis=0)
                diff=weekly-expected;lo,hi=intervals(diff)
                clocks.append(dict(resolution=resolution,method=method,actual=weekly.sum(),expected=expected.sum(),
                    diff=diff.sum(),lo=lo,hi=hi,null_prob_ge=(1+(distribution>=weekly.sum()).sum())/(len(distribution)+1),
                    submitted=chosen.sum(),null_submitted=n.mean(),null_sd_submitted=n.std(),draws=len(distribution)))
    pd.DataFrame(summary).to_csv(HERE/"released_thresholds.csv",index=False)
    pd.DataFrame(clocks).to_csv(HERE/"released_controls.csv",index=False)
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    print(pd.DataFrame(clocks).round(3).to_string(index=False))


if __name__=="__main__":main()
