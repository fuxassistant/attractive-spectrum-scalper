"""Matched probabilities, exposure, native cash, and frozen-input interventions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,CatBoostRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from train import HERE,BANK,Bank


def intervals(v,mode):
    x=np.asarray(v,float)
    rng=np.random.default_rng(46083)
    n=len(x);starts=rng.integers(n,size=(4000,(n+3)//4))
    indices=((starts[:,:,None]+np.arange(4))%n).reshape(len(starts),-1)[:,:n]
    values=x[indices]
    stats=values.sum(axis=1) if mode=="sum" else np.nanmean(values,axis=1)
    return np.quantile(stats,[.025,.975])


def auc(y,p):
    return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan


def setting_rows(rows,variant,scope):
    p=rows["p_follow_"+variant].to_numpy()
    ev_f=rows["ev_follow_"+variant].to_numpy()
    ev_i=rows["ev_invert_"+variant].to_numpy()
    f=rows.cash_follow.to_numpy(dtype=np.float64);inv=rows.cash_invert.to_numpy(dtype=np.float64)
    known=np.isfinite(f)&np.isfinite(inv)
    pred=[("sign50",np.where(p>=.5,1,-1)),
          ("confidence55",np.select([p>=.55,p<=.45],[1,-1],default=0)),
          ("positive_cash",np.where(np.maximum(ev_f,ev_i)>0,np.where(ev_f>=ev_i,1,-1),0))]
    idxs=rows.groupby("fold_id",sort=True).indices
    groups=rows.groupby(["date","scale","family","session_bucket","side"],sort=False).ngroup().to_numpy()
    n=np.bincount(groups)
    fpool=np.bincount(groups,weights=np.nan_to_num(f))/n
    ipool=np.bincount(groups,weights=np.nan_to_num(inv))/n
    out=[];teachers=[]
    for target,score in [("fast",rows["p_fast_"+variant]),("direction",rows["p_follow_"+variant])]:
        y=rows[target].to_numpy();pt=score.to_numpy()
        for fold,ix in [(-1,np.arange(len(pt))),*idxs.items()]:
            valid=ix[np.isfinite(y[ix])]
            teachers.append(dict(variant=variant,scope=scope,fold=fold,head=target,n=len(valid),
                auc=auc(y[valid],pt[valid]),brier=np.mean((pt[valid]-y[valid])**2),observed=y[valid].mean(),
                predicted=pt[valid].mean(),accuracy=np.mean((pt[valid]>=.5)==y[valid])))
    for rule,a in pred:
        value=np.select([a==1,a==-1],[f,inv],default=0.)
        pool_cash=np.select([a==1,a==-1],[fpool[groups],ipool[groups]],default=0.)
        for fold,ix in [(-1,np.arange(len(p))),*idxs.items()]:
            act=a[ix]!=0;valid=known[ix]&act
            net=np.sum(value[ix][valid])
            ref=np.sum(pool_cash[ix])
            gain=np.where(known[ix],np.nan_to_num(value[ix])-np.nan_to_num(f[ix]),0.)
            saved_losers=gain[f[ix]<0].sum()
            changed_winners=gain[f[ix]>0].sum()
            changed_flats=gain[f[ix]==0].sum()
            np.testing.assert_allclose(saved_losers+changed_winners+changed_flats,net-np.nansum(f[ix]),atol=1e-6)
            out.append(dict(variant=variant,scope=scope,fold=fold,rule=rule,slots=len(ix),admitted=act.sum(),
                known=valid.sum(),unknown=(act&~known[ix]).sum(),follows=(a[ix]==1).sum(),inverts=(a[ix]==-1).sum(),
                net=net,mean=net/valid.sum() if valid.any() else np.nan,
                matched=ref,net_minus_matched=net-ref,mechanical=np.nansum(f[ix]),wins=(value[ix][valid]>0).sum(),
                differential_on_original_losers=saved_losers,differential_on_original_winners=changed_winners,
                differential_on_original_flats=changed_flats,
                gross_profit=np.nansum(np.maximum(0,value[ix])),gross_loss=-np.nansum(np.minimum(0,value[ix]))))
    return out,teachers


def intervention():
    b=Bank();rows=[]
    for w in [b.folds[0],b.folds[-1]]:
        history,*_=b.sample(w);test=np.arange(w["test_start_idx"],w["test_stop"])
        _,past=b.inputs(history);_,x=b.inputs(test)
        published=pd.read_parquet(HERE/"weekly"/(w["test_start"]+".parquet"))
        published=published[published.variant.eq("price_effort")]
        np.testing.assert_array_equal(published.origin_id,b.meta.origin_id.to_numpy()[test])
        neutral=x.copy();k=-len(b.extra_names)
        group_id=(b.meta.scale.to_numpy()*10).astype(int)*10+b.meta.family.str[-1].astype(int).to_numpy()
        for group in np.unique(group_id[test]):
            h=group_id[history]==group;g=group_id[test]==group
            neutral[g,k:]=np.nanmedian(past[h,k:],axis=0)
        for head,cls in [("fast",CatBoostClassifier),("side",CatBoostClassifier),("cash",CatBoostRegressor)]:
            m=cls();m.load_model(str(HERE/"weekly"/f'{w["test_start"]}_price_effort_{head}.cbm'))
            if head=="cash":
                fitted=m.predict(x,thread_count=1)*b.meta.scale.to_numpy()[test,None]
                erased=m.predict(neutral,thread_count=1)*b.meta.scale.to_numpy()[test,None]
                np.testing.assert_allclose(fitted,published[["ev_follow","ev_invert"]],atol=1e-10,rtol=1e-10)
                change_actions=(np.argmax(np.column_stack([np.zeros(len(x)),fitted]),axis=1)!=
                                np.argmax(np.column_stack([np.zeros(len(x)),erased]),axis=1)).sum()
            else:
                fitted=m.predict_proba(x,thread_count=1)[:,1]
                erased=m.predict_proba(neutral,thread_count=1)[:,1]
                np.testing.assert_allclose(fitted,published["p_fast" if head=="fast" else "p_follow"],
                                           atol=1e-10,rtol=1e-10)
                change_actions=((fitted>=.5)!=(erased>=.5)).sum()
            imp=m.get_feature_importance(thread_count=1)[k:]
            rows.append(dict(week=w["test_start"],head=head,n=len(x),relative_importance13=imp.sum(),
                top_effort=b.extra_names[np.argmax(imp)],top_score=imp.max(),mean_absolute_change=np.mean(np.abs(fitted-erased)),
                maximum_absolute_change=np.max(np.abs(fitted-erased)),changed_actions=change_actions))
    pd.DataFrame(rows).to_csv(HERE/"intervention.csv",index=False)


def main():
    meta=pd.read_parquet(BANK/"meta.parquet",columns=["origin_id","date","fold_id","scale","family","session_bucket","side"])
    with np.load(BANK/"arrays.npz") as z:
        meta["direction"]=z["y_dir"];meta["cash_follow"]=z["cash_follow"];meta["cash_invert"]=z["cash_invert"]
    fast=pd.read_parquet(BANK/"early_break.parquet",columns=["origin_id","fast_signal"])
    np.testing.assert_array_equal(meta.origin_id,fast.origin_id);meta["fast"]=fast.fast_signal
    accounts=pd.read_parquet(BANK/"accounts.parquet",columns=["origin_id","common"])
    test=meta.merge(accounts,on="origin_id",validate="one_to_one")
    p=pd.read_parquet(HERE/"predictions.parquet")
    assert p[["p_follow","p_fast","ev_follow","ev_invert"]].notna().all().all()
    assert p[["p_follow","p_fast"]].ge(0).all().all() and p[["p_follow","p_fast"]].le(1).all().all()
    for v in ["price","price_effort"]:
        g=p[p.variant.eq(v)].drop(columns=["variant","fold_id"])
        g=g.rename(columns={c:c+"_"+v for c in g if c!="origin_id"})
        test=test.merge(g,on="origin_id",validate="one_to_one")
    assert len(test)==691672 and test.common.sum()==222611
    groups=[("common",test[test.common]),("all_fixed",test),*[(f"Re{int(s*100)}",g) for s,g in test.groupby("scale")]]
    money=[];teachers=[]
    for scope,g in groups:
        for variant in ["price","price_effort"]:
            a,b=setting_rows(g.reset_index(drop=True),variant,scope);money.extend(a);teachers.extend(b)
    economic=pd.DataFrame(money);scores=pd.DataFrame(teachers)
    economic.to_csv(HERE/"economics.csv",index=False);scores.to_csv(HERE/"scores.csv",index=False)
    paired=[]
    for frame,method,measures in [(economic,"rule",[("net","sum"),("net_minus_matched","sum")]),(scores,"head",[("auc","mean"),("brier","mean")])]:
        for (scope,name),g in frame[frame.fold>=0].groupby(["scope",method]):
            for measure,operation in measures:
                table=g.pivot(index="fold",columns="variant",values=measure)
                assert len(table)==44
                diff=table.price_effort-table.price
                lo,hi=intervals(diff,operation)
                paired.append(dict(scope=scope,task=name,measure=measure,delta=diff.sum() if operation=="sum" else diff.mean(),
                    ci_low=lo,ci_high=hi,weeks_with_data=diff.notna().sum(),
                    improved_weeks=int((diff<0 if measure=="brier" else diff>0).sum())))
    pd.DataFrame(paired).to_csv(HERE/"paired.csv",index=False)
    with threadpool_limits(1):intervention()
    profile=pd.read_csv(HERE/"weekly_samples.csv")
    receipt=dict(outer_slots=len(test),account_slots=int(test.common.sum()),total_predictions=len(p),
                 variants=sorted(p.variant.unique()),completed_weekly_pairs=len(profile),
                 earliest_and_latest_retained_models_reproduce_predictions=True,
                 common_inputs_and_source_order="verified by preflight.json",
                 known_cash_reconciliation="every week and rule, all cohorts",
                 training_sample_min=int(profile.n_selected.min()),training_sample_max=int(profile.n_selected.max()))
    (HERE/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(pd.DataFrame(paired).query("scope=='common'").round(5).to_string(index=False))


if __name__=="__main__":main()
