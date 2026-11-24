"""Mechanical economic reference and hindsight separation on the six new native clocks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from build_small import HERE,fixed


def boot_total(weeks):
    v=np.asarray(weeks,dtype=float)
    rng=np.random.default_rng(12193)
    starts=rng.integers(len(v),size=(4000,(len(v)+3)//4))
    indices=((starts[:,:,None]+np.arange(4))%len(v)).reshape(4000,-1)[:,:len(v)]
    return np.quantile(v[indices].sum(axis=1),[.025,.975])


def main():
    data=pd.read_parquet(HERE/"meta.parquet")
    with np.load(HERE/"arrays.npz") as bank:
        for c in ["cash_follow","cash_invert","y_break","y_dir","y_reach"]:
            data[c]=bank[c].astype(float)
    data=data[data.fold_id>=0].reset_index(drop=True)
    assert data.groupby("fold_id").ngroups==44
    frame=data.sort_values(["signal_ns","priority","origin_id"],kind="stable")
    np.testing.assert_array_equal(frame.origin_id,data.origin_id)
    common,_=fixed(frame.signal_ns.to_numpy(),frame.exit_ns.to_numpy(),-1)
    frame["common"]=common
    compact=frame[["origin_id","fold_id","common"]]
    compact.to_parquet(HERE/"accounts.parquet",index=False)
    cohorts=[("one_position",frame[frame.common]),*[(f"Re{int(100*s)}/{fam[-1]}",p)
             for (s,fam),p in frame.groupby(["scale","family"],sort=True)]]
    counts=[];money=[];weekly=[];ordering=[]
    for name,rows in cohorts:
        f=rows.cash_follow.to_numpy();inv=rows.cash_invert.to_numpy()
        duration=(rows.exit_ns.to_numpy()-rows.entry_ns.to_numpy())/1e9
        known=np.isfinite(f)&np.isfinite(inv)
        reach=rows.y_reach.notna()
        directional=rows.y_dir.notna()
        frac=rows.y_dir.to_numpy()
        mid=(f-inv)/2;friction=-(f+inv)/2
        trigger=rows.maturity_15_ns.to_numpy()
        closed=rows.exit_ns.to_numpy()
        event=np.isfinite(frac)&known
        for phase,flag in [("all_material",event),("before_exit",event&(trigger<closed)),
                           ("at_exit",event&(trigger==closed)),("after_exit",event&(trigger>closed))]:
            n=flag.sum()
            if n==0:continue
            choose=np.where(frac[flag]==1,f[flag],inv[flag])
            right=np.where(frac[flag]==1,mid[flag],-mid[flag])
            ordering.append(dict(account=name,phase=phase,n=n,share_among_reached_known=n/event.sum(),
                                 median_contact_minus_exit_s=np.median((trigger[flag]-closed[flag])/1e9),
                                 first_move_matches_better_cash=np.mean(right[mid[flag]!=0]>0) if np.any(mid[flag]!=0) else np.nan,
                                 oracle_first_side_mean=choose.mean(), oracle_cash_side_mean=np.maximum(f[flag],inv[flag]).mean(),
                                 oracle_first_side_loss_fraction=np.mean(choose<0),mean_spread=friction[flag].mean()))
        counts.append(dict(account=name,slots=len(rows),cash_known=known.sum(),cash_unknown=(~known).sum(),
            reached_known=reach.sum(),reached_fraction=rows.y_reach.mean(),direction_known=directional.sum(),
            follow_first=rows.y_dir.mean(),break_fraction=rows.y_break.mean(),
            median_hold_s=np.median(duration[known]),mean_signal_spread=rows.x_spread.mean(),
            holding_at_most_one_second=np.mean(duration[known]<=1),holding_at_most_ten_seconds=np.mean(duration[known]<=10),
            mean_friction=np.nanmean(friction),mean_abs_mid=np.nanmean(np.abs(mid)),
            breakeven_weighted_cash_side=.5+.5*np.nansum(friction)/np.nansum(np.abs(mid)),
            mechanical_weighted_cash_side=np.nansum(np.maximum(mid,0))/np.nansum(np.abs(mid)),
            median_signal_span_s=np.median((rows.seq_end_ns-rows.seq_start_ns)/1e9)))
        side=rows.side.to_numpy()
        for rule,act in {
            "mechanical":np.ones(len(rows)),"always_invert":np.full(len(rows),-1),
            "always_long":side,"always_short":-side,
            "oracle_first_2_bodies_wait_unreached":np.select([frac==1,frac==0],[1,-1],default=0),
            "oracle_better_side_on_mechanical_exit":np.where(f>=inv,1,-1)}.items():
            chosen=np.select([act==1,act==-1],[f,inv],default=0.)
            active=(act!=0)&known
            wk=pd.DataFrame({"fold":rows.fold_id.to_numpy(),"cash":np.where(active,chosen,0.),"count":active})
            by=wk.groupby("fold")[["cash","count"]].sum().reindex(range(44),fill_value=0)
            lo,hi=boot_total(by.cash.to_numpy())
            cum=np.cumsum(chosen[active]);dd=np.max(np.maximum.accumulate(np.r_[0,cum])[1:]-cum) if len(cum) else 0.
            money.append(dict(account=name,rule=rule,n_offered=len(rows),n_active=int((act!=0).sum()),
                            known_traded=int(active.sum()),unknown_traded=int(((act!=0)&~known).sum()),
                            net=chosen[active].sum(),avg=chosen[active].mean(),win=np.mean(chosen[active]>0),
                            gross_win=chosen[active&(chosen>0)].sum(),gross_loss=-chosen[active&(chosen<0)].sum(),
                            max_dd_known=dd,positive_weeks=int((by.cash>0).sum()),ci_low=lo,ci_high=hi))
            weekly.extend(dict(account=name,rule=rule,fold_id=int(i),cash=v.cash,count=int(v["count"])) for i,v in by.iterrows())
    pd.DataFrame(counts).to_csv(HERE/"mechanical_support.csv",index=False)
    results=pd.DataFrame(money)
    results.to_csv(HERE/"mechanical_economics.csv",index=False)
    pd.DataFrame(weekly).to_csv(HERE/"mechanical_weeks.csv",index=False)
    pd.DataFrame(ordering).to_csv(HERE/"first_touch_vs_exit.csv",index=False)
    print(results[results.rule=="mechanical"][["account","n_offered","known_traded","unknown_traded","net","avg","positive_weeks"]].round(3).to_string(index=False))


if __name__=="__main__":main()
