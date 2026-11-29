"""Replay the same sparse positive-cash rule with free capital; retain missing executions."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from train import BANK,HERE
from assess import intervals


@njit(cache=True)
def admit(ix,signal,exit_at):
    free=-1
    use=np.empty(len(ix),np.int64);n=0
    for i in ix:
        if signal[i]>=free:
            use[n]=i;n+=1
            free=exit_at[i] if exit_at[i]>=0 else signal[i]+901_000_000_000
    return use[:n]


def value(action,idx,f,opp,fold):
    pay=np.where(action[idx]==1,f[idx],opp[idx])
    known=np.isfinite(pay)
    weekly=np.bincount(fold[idx],weights=np.nan_to_num(pay),minlength=44)
    return pay,known,weekly


def main():
    m=pd.read_parquet(BANK/"meta.parquet",columns=["origin_id","signal_ns","entry_ns","exit_ns","priority","fold_id",
                                               "side","scale","family","date","session_bucket"])
    z=np.load(BANK/"arrays.npz");m["follow"]=z["cash_follow"].astype(float);m["opp"]=z["cash_invert"].astype(float)
    reference=pd.read_parquet(BANK/"accounts.parquet")
    m=m.merge(reference,on=["origin_id","fold_id"],validate="one_to_one")
    m=m.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    result=pd.read_parquet(HERE/"predictions.parquet",columns=["origin_id","variant","ev_follow","ev_invert"])
    signal=m.signal_ns.to_numpy();exit_at=m.exit_ns.to_numpy();fold=m.fold_id.to_numpy()
    f=m.follow.to_numpy();opp=m.opp.to_numpy()
    common=np.flatnonzero(m.common)
    np.testing.assert_array_equal(admit(np.arange(len(m)),signal,exit_at),common)
    banks=m.groupby(["date","scale","family","session_bucket","side"]).indices
    rows=[];weeks=[];receipts=[]
    rng=np.random.default_rng(88217)
    for variant,s in result.groupby("variant"):
        p=s.set_index("origin_id").loc[m.origin_id]
        action=np.where(np.maximum(p.ev_follow,p.ev_invert)>0,np.where(p.ev_follow>=p.ev_invert,1,-1),0).astype(int)
        rec=np.flatnonzero(action)
        frozen=common[action[common]!=0]
        free=admit(rec,signal,exit_at)
        vulnerable= [(np.asarray(pos),action[pos][action[pos]!=0]) for pos in banks.values() if np.any(action[pos])]
        random_week=[];random_counts=[]
        for _ in range(500):
            chosen=np.concatenate([rng.choice(pos,size=len(a),replace=False) for pos,a in vulnerable])
            sides=np.concatenate([rng.permutation(a) for _,a in vulnerable])
            q=np.zeros(len(action),np.int8);q[chosen]=sides
            use=admit(np.sort(chosen),signal,exit_at)
            _,observed,cash=value(q,use,f,opp,fold)
            random_week.append(cash);random_counts.append(observed.sum())
        random_week=np.asarray(random_week)
        for account,used in [("reserved",frozen),("free",free)]:
            pay,ok,cash=value(action,used,f,opp,fold)
            lo,hi=intervals(cash,"sum");net=pay[ok].sum()
            out=dict(variant=variant,account=account,offers=len(m),recommended=len(rec),active=len(used),known=ok.sum(),
                    unknown=(~ok).sum(),net=net,win_rate=(pay[ok]>0).mean(),ci_low=lo,ci_high=hi,
                    positive_weeks=(cash>0).sum(),minus_best_week=net-cash.max(),
                    same_places_follow=np.nansum(f[used]),same_places_invert=np.nansum(opp[used]),
                    after_extra_tick=net-.1*ok.sum(),sum_large_wins=np.nansum(np.where(pay>6,pay,0.)))
            if account=="free":
                expected=random_week.mean(axis=0);random_pnl=random_week.sum(axis=1)
                delta=cash-expected
                sl,su=intervals(delta,"sum")
                out.update(matched_cash=expected.sum(),matched_mean_known=np.mean(random_counts),
                           delta_matched=delta.sum(),delta_ci_low=sl,delta_ci_high=su,
                           random_ge_rate=(1+sum(random_pnl>=net))/(1+len(random_pnl)))
                receipts.append(m.iloc[used][["origin_id","date","signal_ns","exit_ns","side","scale","family","fold_id"]].
                                assign(variant=variant,action=action[used],earned=pay))
            rows.append(out)
            weeks.extend(dict(variant=variant,account=account,fold_id=i,net=x) for i,x in enumerate(cash))
    summary=pd.DataFrame(rows);summary.to_csv(HERE/"released_cash.csv",index=False)
    pd.DataFrame(weeks).to_csv(HERE/"released_cash_weeks.csv",index=False)
    pd.concat(receipts,ignore_index=True).to_parquet(HERE/"released_cash_trades.parquet",index=False)
    print(summary[["variant","account","recommended","known","unknown","net","ci_low","ci_high","delta_matched","minus_best_week"]].round(2).to_string(index=False))


if __name__=="__main__":main()
