"""Frozen, paired weekly teacher and economic evaluation. Inputs are hold-forward predictions only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ledger import HERE, RUN


def auc(y,score):
    pos=y==1
    n=int(pos.sum())
    if n==0 or n==len(pos):return np.nan
    ranks=rankdata(score,method="average").astype(np.float64)
    return (ranks[pos].sum()-n*(n+1)/2)/(n*(len(pos)-n))


def max_dd(values):
    line=np.r_[0.,np.cumsum(values)]
    return (np.maximum.accumulate(line)-line).max()


def ci(values):
    vals=np.asarray(values)
    if len(vals)<4:return (np.nan,np.nan)
    rng=np.random.default_rng(20261124)
    count=(len(vals)+3)//4
    starts=rng.integers(len(vals),size=(3000,count))
    indices=(starts[:,:,None]+np.arange(4)[None,None,:])%len(vals)
    bootstrap=vals[indices.reshape(3000,-1)[:,:len(vals)]].sum(axis=1)
    return np.quantile(bootstrap,[.025,.975])


def group_index(frame,names):
    return frame.groupby(names,sort=True,observed=True,dropna=False).ngroup().to_numpy()


def teacher(g,summary,account,variant):
    heads=[("direction15","p_follow","y_follow"),("reach15","p_reach","y_reach"),
           ("break15","p_break","y_break"),("direction_score_for_cash_side","p_follow","y_cash_side")]
    if "p_trade" in g and g.p_trade.notna().all():
        heads.append(("cash_side","p_trade","y_cash_side"))
    if "p_break_external" in g:
        heads.append(("break15_external","p_break_external","y_break"))
    for name, probability,label in heads:
        if probability not in g:continue
        weekly=[]
        for week,h in [("overall",g),*g.groupby("week",sort=True)]:
            y=h[label].to_numpy(dtype=float)
            score=h[probability].to_numpy(dtype=float)
            observed=np.isfinite(y)&np.isfinite(score)
            y,score=y[observed],score[observed]
            if len(y):
                assert ((score>=0)&(score<=1)).all(),(variant,probability,score.min(),score.max())
                record=dict(auc=auc(y,score),brier=np.mean((score-y)**2),
                    prevalence=y.mean(),predicted=score.mean(),accuracy=np.mean((score>=.5)==y))
            else:
                record=dict(auc=np.nan,brier=np.nan,prevalence=np.nan,predicted=np.nan,accuracy=np.nan)
            weekly.append(dict(variant=variant,account=account,head=name,week=week,slots=len(h),known=len(y),**record))
        valid=[r for r in weekly[1:] if np.isfinite(r["auc"])]
        weekly[0]["auc_equal_week"]=np.mean([r["auc"] for r in valid]) if valid else np.nan
        weekly[0]["weeks_auc"]=len(valid)
        summary.extend(weekly)


def select_rules(g):
    p=g.p_follow.to_numpy()
    if not np.isfinite(p).all():raise ValueError("p_follow missing on an eligible test origin")
    chosen=np.where(p>=.5,1,-1)
    spread_ok=(g.x_spread<=g.scale/4).to_numpy()
    yield "side50",chosen
    yield "side50_spread_quarter",np.where(spread_ok,chosen,0)
    yield "confidence55",np.select([p>=.55,p<=.45],[1,-1],default=0)
    if {"ev_follow","ev_invert"}<=set(g):
        f,i=g.ev_follow.to_numpy(),g.ev_invert.to_numpy()
        if np.isfinite(f).any() or np.isfinite(i).any():
            if not (np.isfinite(f).all() and np.isfinite(i).all()):raise ValueError("cash heads partially missing")
            cash_action=np.where(np.maximum(f,i)>0,np.where(f>=i,1,-1),0)
            yield "cash_head",cash_action
            yield "cash_head_spread_quarter",np.where(spread_ok,cash_action,0)
            yield "cash_side_always",np.where(f>=i,1,-1)
    if "p_trade" in g and g.p_trade.notna().all():
        yield "trade_side50",np.where(g.p_trade.to_numpy()>=.5,1,-1)
    if "action" in g and g.action.notna().all():
        assert g.action.isin([-1,0,1]).all()
        yield "past_tuned",g.action.to_numpy(dtype=int)
    if "action_rank50" in g and g.action_rank50.notna().all():
        assert g.action_rank50.isin([-1,0,1]).all()
        yield "past_rank50",g.action_rank50.to_numpy(dtype=int)
    if "action_race_rule" in g and g.action_race_rule.notna().all():
        assert g.action_race_rule.isin([-1,0,1]).all()
        yield "race_rule",g.action_race_rule.to_numpy(dtype=int)


def matched_random(h,known,side):
    """Conditional mean of all permutations on known, matched outcome opportunities."""
    matched=np.full(len(h),np.nan)
    if not known.any():return matched
    g=h[known]
    strata=group_index(g,["date","session_bucket","base","side"])
    n=np.bincount(strata)
    keep_f=np.bincount(strata,weights=(side[known]==1))/n
    keep_i=np.bincount(strata,weights=(side[known]==-1))/n
    matched[known]=keep_f[strata]*g.follow+keep_i[strata]*g.opp
    return matched


def summarize(g,side,variant,account,rule,rows):
    known=g.follow.notna().to_numpy()
    allowed=side!=0
    result=np.select([side==1,side==-1],[g.follow,g.opp],default=0.)
    control=matched_random(g,known,side)
    actual=np.where(known,result,0.)
    mech=np.where(known,g.follow,0.)
    expected=np.where(known,control,0.)
    signed=np.sign(g.side.to_numpy()*side)
    # For the common two execution clocks these are exact native mid returns and spread costs.
    mid_return=(g.long.to_numpy()-g.short.to_numpy())/2
    cost=-(g.long.to_numpy()+g.short.to_numpy())/2
    np.testing.assert_allclose(actual[known],
        (signed[known]*mid_return[known]-allowed[known]*cost[known]),atol=1e-9)
    pieces=[]
    weeks=g.week.to_numpy()
    week_labels=np.unique(weeks)
    spans=[("overall",np.arange(len(g))),*((w,np.flatnonzero(weeks==w)) for w in week_labels)]
    if account=="common":
        spans.extend((name,np.flatnonzero(g.ct_period.eq(name).to_numpy())) for name in sorted(g.ct_period.dropna().unique()))
    for window,idx in spans:
        active=allowed[idx]
        k=known[idx]
        vals=result[idx][k&active]
        wins=vals[vals>0].sum()
        losses=-vals[vals<0].sum()
        av=actual[idx].sum()
        own_side=signed[idx]
        null=expected[idx].sum()
        fixed=mech[idx].sum()
        diff=actual[idx]-mech[idx]
        gain_on_losses=diff[(mech[idx]<0)&k].sum()
        gain_on_winners=diff[(mech[idx]>0)&k].sum()
        gain_on_flats=diff[(mech[idx]==0)&k].sum()
        np.testing.assert_allclose(gain_on_losses+gain_on_winners+gain_on_flats,av-fixed,atol=1e-7)
        taken=idx[k&active]
        friction=cost[taken].sum()
        usable=np.abs(mid_return[taken]).sum()
        mid_edge=np.sum(mid_return[taken]*signed[taken])
        weight_accuracy=(1+mid_edge/usable)/2 if usable>0 else np.nan
        required=(1+friction/usable)/2 if usable>0 else np.nan
        pieces.append(dict(variant=variant,account=account,rule=rule,week=window,slots=len(idx),
             traded=int(active.sum()),long=int((own_side==1).sum()),short=int((own_side==-1).sum()),
             follows=int((side[idx]==1).sum()),inverts=int((side[idx]==-1).sum()),skips=int((side[idx]==0).sum()),
             known_traded=len(vals),unknown_traded=int((active&~k).sum()),unknown_slots=int((~k).sum()),
             win_rate=np.mean(vals>0) if len(vals) else np.nan,net=av,
             avg=vals.mean() if len(vals) else np.nan,gross_win=wins,gross_loss=losses,mechanical=fixed,
             midpoint_gross=mid_edge,spread_cost=friction,absolute_mid_move=usable,
             weighted_side_accuracy=weight_accuracy,breakeven_weighted_accuracy=required,
             weighted_accuracy_shortfall=required-weight_accuracy,
             delta_original_losers=gain_on_losses,delta_original_winners=gain_on_winners,
             delta_original_flats=gain_on_flats,clipped_net_4=np.clip(vals,-4,4).sum(),
             clipped_net_8=np.clip(vals,-8,8).sum(),
             delta_mechanical=av-fixed,matched_random=null,delta_random=av-null,
             always_long_same_admitted=np.nansum(g.long.to_numpy()[idx][active]),
             always_short_same_admitted=np.nansum(g.short.to_numpy()[idx][active]),
             max_dd_known=max_dd(actual[idx]),q05=np.quantile(vals,.05) if len(vals) else np.nan,
             worst=vals.min() if len(vals) else np.nan))
    weekly=pieces[1:len(week_labels)+1]
    nets=np.array([e["net"] for e in weekly])
    sums=pieces[0]
    sums["positive_weeks"]=int((nets>0).sum())
    sums["active_weeks"]=sum(e["known_traded"]>0 for e in weekly)
    sums["minus_best_week"]=sums["net"]-nets.max()
    continuous=(np.diff(pd.to_datetime(week_labels).to_numpy("datetime64[D]")).astype(int)==7).all()
    for key in ["net","delta_random","delta_mechanical"]:
        lo,hi=ci([e[key] for e in weekly]) if continuous else (np.nan,np.nan)
        sums[key+"_lo"],sums[key+"_hi"]=lo,hi
    np.testing.assert_allclose(sums["net"],nets.sum(),atol=1e-8)
    rows.extend(pieces)


def evaluate(g,variant,policies,heads,controls=False,by_family=True):
    accounts=[("common",g[g.common])]
    if by_family:accounts.extend(g.groupby("base",sort=True))
    for account,h in accounts:
        if not len(h):continue
        h=h.sort_values(["signal_ns","priority"])
        if not controls:teacher(h,heads,account,variant)
        if controls:
            flags=np.ones(len(h),dtype=int)
            rules={"mechanical":flags,"inverse":-flags,"long":h.side.to_numpy(),
                   "short":-h.side.to_numpy(),"wait":flags*0,
                   "mechanical_spread_quarter":(h.x_spread<=h.scale/4).to_numpy(dtype=int)}
        else:rules=dict(select_rules(h))
        for label,action in rules.items():
            summarize(h,action,variant,account,label,policies)
        if controls:
            hist=h[h.take_CT.notna()].copy()
            if len(hist):
                summarize(hist,hist.take_CT.astype(int).to_numpy(),"prior_CT",account,"take_known_OOF",policies)
                summarize(hist,np.ones(len(hist),dtype=int),"prior_CT",account,"all_on_same_OOF",policies)


def check_prediction(p,ledger,variant,allow_partial=False):
    if p.origin_id.duplicated().any():raise ValueError(variant+" duplicate predictions for origin")
    if set(p.origin_id)-set(ledger.origin_id):
        raise ValueError(variant+" predictions outside evaluation clock")
    if not allow_partial and set(p.origin_id)!=set(ledger.origin_id):
        raise ValueError(variant+" missing test origins")
    if "fold" in p and p.fold.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        expected=ledger.set_index("origin_id").loc[p.origin_id,"week"]
        np.testing.assert_array_equal(expected.to_numpy(),p.fold.astype(str))
    if "fold_id" in p:
        fold_map={item["test_start"]:item["fold_id"] for item in json.loads((RUN/"data/folds.json").read_text())}
        expected=ledger.set_index("origin_id").loc[p.origin_id,"week"].map(fold_map)
        np.testing.assert_array_equal(expected.to_numpy(),p.fold_id.to_numpy())
    wanted=[k for k in ["origin_id","p_follow","p_break","p_reach","p_break_external",
                          "ev_follow","ev_invert","action","action_rank50","action_race_rule","p_trade"] if k in p]
    return ledger.merge(p[wanted],on="origin_id",validate="1:1",how="inner")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pred",type=Path)
    parser.add_argument("--name",default="baseline")
    parser.add_argument("--variants",nargs="+")
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--common-only",action="store_true")
    args=parser.parse_args()
    d=pd.read_parquet(HERE/"ledger.parquet")
    rows,heads=[],[]
    if args.pred:
        p=pd.read_parquet(args.pred)
        if "variant" not in p:p["variant"]=args.name
        if args.variants:p=p[p.variant.isin(args.variants)]
        if p.empty:raise ValueError("No forecasts for requested variants in "+str(args.pred))
        for name,q in p.groupby("variant"):
            joined=check_prediction(q,d,str(name),args.allow_partial)
            evaluate(joined,str(name),rows,heads,by_family=not args.common_only)
    else:evaluate(d,"control",rows,heads,controls=True,by_family=not args.common_only)
    frame=pd.DataFrame(rows)
    frame.to_parquet(HERE/(args.name+"_economics.parquet"),index=False)
    frame[frame.week.eq("overall")].to_csv(HERE/(args.name+"_economics.csv"),index=False)
    if heads:
        teachers=pd.DataFrame(heads)
        teachers.to_parquet(HERE/(args.name+"_teachers.parquet"),index=False)
        teachers[teachers.week.eq("overall")].to_csv(HERE/(args.name+"_teachers.csv"),index=False)
    print(args.name,"economic groups",len(frame),"teacher groups",len(heads),flush=True)


if __name__=="__main__":main()
