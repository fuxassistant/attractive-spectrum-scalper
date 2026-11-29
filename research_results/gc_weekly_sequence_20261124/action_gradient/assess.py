"""Actual USD/oz, activity, missed winners and saved losses under two capital clocks."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from train import CONFIGS, HERE, RUN
sys.path.insert(0,str(RUN/"evaluation"))
from evaluate import auc, ci, summarize


def order_book():
    d = pd.read_parquet(RUN/"evaluation/ledger.parquet")
    return d.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)


def policies(p,name):
    mode,quota,_,_ = CONFIGS[name]
    if mode=="ev":
        return [("free",p.free_action),*(("q"+str(q),p["action"+str(q)]) for q in [25,50,75])]
    if quota is None:
        return [("free",p.free_action),("q50",p.action50)]
    return [("q"+str(round(100*quota)),p["action"+str(round(100*quota))]),("free",p.free_action)]


def source(name,d):
    model = HERE/"models"/name
    p = pd.read_parquet(model/"predictions.parquet").set_index("origin_id",verify_integrity=True).loc[d.origin_id]
    assert p.fold.tolist()==d.week.tolist() and len(p)==44200
    return p


@njit
def free_queue(clock,close,actions):
    chosen = np.zeros(len(clock),np.bool_)
    free = -1
    for i in range(len(clock)):
        if actions[i] and clock[i]>=free:
            chosen[i] = True
            free = close[i] if close[i]>=0 else clock[i]+901_000_000_000
    return chosen


@njit
def null_release(clock,close,actions,f,b,week,order,bounds,nweeks,draws):
    np.random.seed(6411)
    cash = np.zeros((draws,nweeks))
    admissions = np.zeros(draws)
    for k in range(draws):
        shuffled = actions.copy()
        for left,right in zip(bounds[:-1],bounds[1:]):
            for j in range(right-1,left,-1):
                i = np.random.randint(left,j+1)
                a,bid = order[i],order[j]
                shuffled[a],shuffled[bid] = shuffled[bid],shuffled[a]
        selected = free_queue(clock,close,shuffled)
        for j in range(len(selected)):
            if selected[j]:
                admissions[k] += 1
                money = f[j] if shuffled[j]==1 else b[j]
                if np.isfinite(money):cash[k,week[j]] += money
    return cash,admissions


def assign_money(d,action):
    return np.where(action==0,0.,np.where(action==1,d.follow.to_numpy(),d.opp.to_numpy()))


def decompose(name,rule,account,d,action):
    # At admitted slots, include WAIT and measure actual observed cash versus FOLLOW.
    known = d.follow.notna().to_numpy()
    f = d.follow.to_numpy()[known]
    inv = d.opp.to_numpy()[known]
    a = action[known]
    money = np.select([a==1,a==-1],[f,inv],default=0.)
    change = money-f
    masks = [f<0,f>0,f==0]
    rescued_by_wait = -f[(a==0)&masks[0]].sum()
    missed_by_wait = f[(a==0)&masks[1]].sum()
    inversion_delta = [change[(a==-1)&z].sum() for z in masks]
    np.testing.assert_allclose(rescued_by_wait-missed_by_wait+sum(inversion_delta),change.sum(),atol=1e-7)
    return dict(variant=name,rule=rule,account=account,slots=len(d),known=len(f),net=money.sum(),
                follow_on_same_slots=f.sum(),delta=change.sum(),on_original_losers=change[masks[0]].sum(),
                on_original_winners=change[masks[1]].sum(),on_original_flats=change[masks[2]].sum(),
                avoided_loss_by_wait=rescued_by_wait,missed_profit_by_wait=missed_by_wait,
                inversion_delta_on_losers=inversion_delta[0],inversion_delta_on_winners=inversion_delta[1],
                inversion_delta_on_flats=inversion_delta[2],new_profitable_from_nonwinner=int(((f<=0)&(money>0)).sum()),
                original_winners_turned_loss=int(((f>0)&(money<0)).sum()),actual_wins=int((money>0).sum()),
                actual_losses=int((money<0).sum()),actual_waits=int((a==0).sum()),
                utility_tanh4=np.tanh(money/4).sum(),utility_tanh4_follow=np.tanh(f/4).sum(),
                utility_tanh4_invert=np.tanh(inv/4).sum(),utility_tanh12=np.tanh(money/12).sum(),
                cash_when_abs_above4=money[np.abs(money)>4].sum(),cash_when_abs_at_most4=money[np.abs(money)<=4].sum(),
                positive_cash_above4=money[money>4].sum(),negative_cash_below_minus4=money[money < -4].sum())


def assess(names,draws):
    d = order_book()
    mask = d.common.to_numpy()
    slots = d[mask].reset_index(drop=True)
    clock = d.signal_ns.to_numpy()
    close = d.exit_ns.to_numpy()
    mechanics = np.ones(len(d),np.int8)
    np.testing.assert_array_equal(free_queue(clock,close,mechanics),mask)
    week = pd.Categorical(d.week,ordered=True)
    codes = week.codes.astype(np.int64)
    count = len(week.categories)
    f,b = d.follow.to_numpy(),d.opp.to_numpy()
    group = d.groupby(["date","base","side","session_bucket"],sort=True).ngroup().to_numpy()
    order = np.argsort(group,kind="stable")
    bounds = np.r_[0,np.flatnonzero(np.diff(group[order]))+1,len(group)]
    economies,attribution,release,week_rows,diagnostics = [],[],[],[],[]
    for name in names:
        p = source(name,d)
        for rule,values in policies(p,name):
            act = values.to_numpy(dtype=np.int8)
            assert set(np.unique(act)).issubset({-1,0,1})
            summarize(slots,act[mask],name,"common",rule,economies)
            attribution.append(decompose(name,rule,"common",slots,act[mask]))
            chosen = free_queue(clock,close,act)
            known = chosen & np.isfinite(f)
            cash = assign_money(d,act)
            weekly = np.bincount(codes,weights=np.where(known,cash,0),minlength=count)
            benchmark,admissions = null_release(clock,close,act,f,b,codes,order,bounds,count,draws)
            net = weekly.sum()
            null = benchmark.mean(axis=0)
            lo,hi = ci(weekly)
            low,high = ci(weekly-null)
            # Known marks for released trades; the 44-week zero policy is always available.
            release.append(dict(variant=name,rule=rule,requests=int((act!=0).sum()),admitted=int(chosen.sum()),
                known=known.sum(),unknown=(chosen&~known).sum(),known_fraction=known.sum()/max(1,chosen.sum()),
                net=net,avg=net/max(1,known.sum()),net_lo=lo,net_hi=hi,positive_weeks=(weekly>1e-8).sum(),
                active_weeks=(np.bincount(codes,weights=known,minlength=count)>0).sum(),minus_best_week=net-weekly.max(),
                permuted_net=null.sum(),delta_to_permutation=net-null.sum(),delta_lo=low,delta_hi=high,
                null_admitted=admissions.mean(),null_draws=draws,
                p_permuted_ge=(1+(benchmark.sum(axis=1)>=net).sum())/(1+draws)))
            # This decomposition compares sides only within admitted released slots; skips outside
            # the trade list have no unique causal cash in an evolving free-capital schedule.
            attribution.append(decompose(name,rule,"released_admitted",d[chosen],act[chosen]))
            for k,label in enumerate(week.categories):
                h = codes==k
                week_rows.append(dict(variant=name,rule=rule,week=label,eligible=h.sum(),requests=((act!=0)&h).sum(),
                    admitted=(chosen&h).sum(),known=(known&h).sum(),net=weekly[k],permuted_net=null[k]))
            known_side = mask & np.isfinite(f) & (f!=b)
            decision_score = p.direction.to_numpy()
            # This AUC is optional and coarse: direction is only a binary sign, no claim
            # that it estimates a calibrated geometric first-passage probability.
            ready = mask & np.isfinite(f)
            good = np.maximum(f[ready],b[ready])>0
            diagnostics.append(dict(variant=name,rule=rule,common_slots=mask.sum(),
                activity=(act[mask]!=0).mean(),all_offer_activity=(act!=0).mean(),
                follow=(act[mask]==1).mean(),invert=(act[mask]==-1).mean(),
                mean_soft=np.nan if p.soft_active.isna().all() else p.soft_active[mask].mean(),
                activity_score_auc_for_either_side_positive=auc(good.astype(int),p.score.to_numpy()[ready]),
                signed_choice_accuracy_on_best_cash=((decision_score[known_side]==1)==(f[known_side]>b[known_side])).mean()))
        print("scored",name,flush=True)
    econ = pd.DataFrame(economies)
    econ.to_parquet(HERE/"fixed_economics.parquet",index=False)
    econ[econ.week.eq("overall")].to_csv(HERE/"fixed_economics.csv",index=False)
    pd.DataFrame(attribution).to_csv(HERE/"cash_decomposition.csv",index=False)
    pd.DataFrame(release).to_csv(HERE/"released_economics.csv",index=False)
    pd.DataFrame(week_rows).to_csv(HERE/"released_weeks.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(HERE/"activity.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants",nargs="+",choices=CONFIGS,default=list(CONFIGS))
    parser.add_argument("--draws",type=int,default=400)
    args = parser.parse_args()
    assess(args.variants,args.draws)
