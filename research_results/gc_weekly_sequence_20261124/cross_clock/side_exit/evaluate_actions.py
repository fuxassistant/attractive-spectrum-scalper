"""Evaluate side-specific actual close prices and an equal-notional two-leg control."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
sys.path.insert(0,str(RUN/"small_models"))
import assess


def get_data():
    m=pd.read_parquet(RUN/"small_bricks/meta.parquet",columns=["origin_id","fold_id","signal_ns","entry_ns",
                        "side","priority","scale","confirmation","session_bucket"])
    marks=pd.read_parquet(HERE.parent/"labels.parquet",columns=["origin_id","exit_5","follow_5","opp_5"])
    alt=pd.read_parquet(HERE/"marks.parquet")
    outer=m[m.fold_id>=0].merge(marks,on="origin_id",validate="one_to_one").merge(alt,on="origin_id",validate="one_to_one")
    return outer.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)


def summary(bank,mask,cash,mid,cost,ident,extra,results,weeks):
    sel=np.asarray(mask,bool);fin=sel&np.isfinite(cash)
    np.testing.assert_allclose(cash[fin],mid[fin]-cost[fin],rtol=1e-8,atol=1e-7)
    assert np.all(cost[fin]>=-1e-6)
    w=pd.Series(cash[fin]).groupby(bank.fold_id.to_numpy()[fin]).sum().reindex(range(44),fill_value=0.)
    lo,hi=assess.evaluate.ci(w)
    results.append(dict(**ident,**extra,admitted=sel.sum(),known=fin.sum(),unknown=sel.sum()-fin.sum(),net=w.sum(),
               gross=mid[fin].sum(),spread=cost[fin].sum(),mean=cash[fin].mean() if fin.any() else np.nan,
               positive_weeks=(w>0).sum(),low=lo,high=hi))
    weeks.append(w.to_frame("net").assign(**ident))


def hedge(d,common,results,weeks):
    # Both positions use 0.5 synthetic ounce. A fixed neutral pair costs one half
    # of the initial spread before the later surviving leg begins to contribute.
    valid=d.follow_5.notna()&d.inverse.notna()
    same=d.exit_5.eq(d.exit_inv)
    ffirst=d.exit_5.lt(d.exit_inv)
    survivor_side=np.where(ffirst,-d.side,d.side)
    b1=np.where(ffirst,d.bid_at_follow,d.bid_at_inverse);a1=np.where(ffirst,d.ask_at_follow,d.ask_at_inverse)
    b2=np.where(ffirst,d.bid_at_inverse,d.bid_at_follow);a2=np.where(ffirst,d.ask_at_inverse,d.ask_at_follow)
    later=np.where(survivor_side>0,b2-a1,b1-a2)/2
    flat=np.where(valid,np.where(same,0.,later),np.nan)
    pair=((d.follow_5+d.inverse)*.5).to_numpy()
    expected_drag=.5*d.entry_spread+np.where(same,.5*(a1-b1),0.)
    np.testing.assert_allclose((flat-pair)[valid],expected_drag[valid],rtol=0.,atol=1e-8)
    flat_gross=np.where(valid&~same,.5*survivor_side*((a2+b2)-(a1+b1))/2,np.where(valid,0.,np.nan))
    ident=dict(model="control",rule="two_legs",release="reserved")
    summary(d,common,pair,flat_gross,flat_gross-pair,ident,dict(asked=len(d)),results,weeks)
    summary(d,common,flat,flat_gross,flat_gross-flat,dict(ident,rule="wait_then_survivor"),dict(asked=len(d)),results,weeks)


def evaluate():
    d=get_data();s=d.signal_ns.to_numpy();old=d.exit_5.to_numpy();inv_end=d.exit_inv.to_numpy()
    known=d.follow_5.notna()&d.inverse.notna()
    old_eff=np.where(old>=0,old,s+901_000_000_000)
    inv_eff=np.where(inv_end>=0,inv_end,s+901_000_000_000)
    reserve=np.maximum(old_eff,inv_eff)
    common=assess.admit(s,reserve,np.ones(len(d),np.int8))
    f=d.follow_5.to_numpy();i_old=d.opp_5.to_numpy();i_new=d.inverse.to_numpy()
    mf=(f-i_old)/2;cf=-(f+i_old)/2
    mi_new=(i_new-d.opposite_at_inv.to_numpy())/2;ci_new=-(i_new+d.opposite_at_inv.to_numpy())/2
    cell=[];scores=[];accounts=[];weeks=[];qweeks=[]
    for name,other in [("original_exit",i_old),("held_side_exit",i_new)]:
        for cohort,sl in [("all",np.ones(len(d),bool)),("reserved",common)]:
            both=sl&known
            aa=f[both]>=1;bb=other[both]>=1
            cell.append(dict(teacher=name,cohort=cohort,submitted=sl.sum(),both_known=both.sum(),
                        only_follow=(aa&~bb).sum(),only_inverse=(bb&~aa).sum(),
                        both_win=(aa&bb).sum(),neither=(~aa&~bb).sum(),same_exit=(d.exit_5.eq(d.exit_inv)&both).sum()))
    for arch in ["lstm","ssd"]:
        files={"original":HERE.parent/"models"/f"{arch}_5"/"predictions.parquet",
               "own":HERE/"models"/arch/"predictions.parquet"}
        for teacher,source in files.items():
            if not source.is_file(): continue
            pred=pd.read_parquet(source,columns=["origin_id","p_follow","p_reach","ev_follow","ev_invert"]).set_index("origin_id")
            pred=pred.loc[d.origin_id]
            p=pred.p_follow.to_numpy();reach=pred.p_reach.to_numpy()
            assert len(p)==691672 and np.isfinite(p).all()
            acts={"side50":np.where(p>=.5,1,-1),"side55":np.select([p>=.55,p<=.45],[1,-1],default=0),
                  "cash":np.where(np.maximum(pred.ev_follow,pred.ev_invert)>0,np.where(pred.ev_follow>=pred.ev_invert,1,-1),0)}
            model=f"{arch}_{teacher}"
            for spec,other,e,m,c in [("original_exit",i_old,old,-mf,cf),("held_side_exit",i_new,inv_end,mi_new,ci_new)]:
                z=known&common
                any_good=np.maximum(f,other)>=1
                for population,ok in [("own_opportunity",z&any_good),
                                   ("both_teachers_opportunity",z&any_good&(np.maximum(f,i_old)>=1)&(np.maximum(f,i_new)>=1))]:
                    ok=np.asarray(ok & (f!=other));y=f>other
                    scores.append(dict(arch=arch,trained=teacher,target=spec,population=population,n=ok.sum(),
                                conditional_auc=roc_auc_score(y[ok],p[ok]),prevalence=y[ok].mean(),
                                reach_auc=roc_auc_score(any_good[z],reach[z])))
                    sub=pd.DataFrame(dict(week=d.fold_id.to_numpy()[ok],label=y[ok],prob=p[ok]))
                    for week,g in sub.groupby("week"):
                        if g.label.nunique()==2:
                            qweeks.append(dict(arch=arch,trained=teacher,target=spec,population=population,
                                         week=week,auc=roc_auc_score(g.label,g.prob)))
                for rule,act in acts.items():
                    for release in ["actual","reserved"]:
                        times=np.where(act==1,old,e)
                        engaged=act!=0
                        take=assess.admit(s,times,engaged) if release=="actual" else common&engaged
                        summary(d,take,np.where(act==1,f,other),np.where(act==1,mf,m),np.where(act==1,cf,c),
                            dict(model=model,rule=rule,release=release+"_"+spec),dict(asked=engaged.sum()),accounts,weeks)
    for action,price,mid,c,end in [("follow",f,mf,cf,old),("invert_old",i_old,-mf,cf,old),
                                   ("invert_own",i_new,mi_new,ci_new,inv_end)]:
        for name,mask in [("reserved",common),("actual",assess.admit(s,end,np.ones(len(s),np.int8)))]:
            summary(d,mask,price,mid,c,dict(model="control",rule=action,release=name),
                    dict(asked=len(d)),accounts,weeks)
    if "entry_spread" in d.columns:
        hedge(d,common,accounts,weeks)
    pd.DataFrame(cell).to_csv(HERE/"label_counts.csv",index=False)
    pd.DataFrame(scores).to_csv(HERE/"ranking.csv",index=False)
    pd.DataFrame(accounts).to_csv(HERE/"accounts.csv",index=False)
    pd.concat(weeks).to_csv(HERE/"weeks.csv")
    pd.DataFrame(qweeks).to_csv(HERE/"ranking_weeks.csv",index=False)
    print(pd.DataFrame(cell).query("cohort=='reserved'").to_string(index=False))
    print(pd.DataFrame(scores).query("population=='both_teachers_opportunity'").round(4).to_string(index=False))


if __name__=="__main__":
    evaluate()
