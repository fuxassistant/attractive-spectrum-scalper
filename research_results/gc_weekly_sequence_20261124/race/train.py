"""Weekly first-event probabilities times historical conditional executable payouts."""
from pathlib import Path
import json
import sys
import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
sys.path.insert(0,str(DATA))
from build import prior

CONFIG=dict(iterations=32,depth=4,learning_rate=.09,l2_leaf_reg=5.,border_count=32,
            random_seed=117,thread_count=1,verbose=False,allow_writing_files=False,
            bootstrap_type="No",random_strength=0.)


def conditional(train,grid,field):
    observed=train.dropna(subset=[field])
    size=observed.groupby(["date","base"])[field].transform("size")
    w=1/size
    w=w/w.groupby(observed.date).transform("sum")
    w=w/w.mean()
    obs=observed.assign(s=observed[field]*w,w=w)
    values=np.full(len(grid),np.average(obs[field],weights=obs.w))
    for names,k in [(["k"],0.),(["base","k"],32.),(["base","session","k"],64.)]:
        stat=obs.groupby(names,sort=False)[["s","w"]].sum()
        idx=grid.k.to_numpy() if len(names)==1 else pd.MultiIndex.from_frame(grid[names])
        agg=stat.reindex(idx).fillna(0.)
        denom=agg.w.to_numpy()+k
        values=np.divide(agg.s.to_numpy()+k*values,denom,out=values.copy(),where=denom>0)
    return values.reshape(-1,6)


def prior_probs(train,grid):
    weights=prior.sample_weights(train)
    obs=train.assign(weight=weights)
    base_mass=obs.groupby("k").weight.sum().reindex(range(6)).fillna(0.).to_numpy()
    prob=base_mass[grid.k.to_numpy()]/base_mass.sum()
    for keys,strength in [(["base"],32.),(["base","session"],64.)]:
        agg=obs.groupby([*keys,"k"]).weight.sum()
        idx=pd.MultiIndex.from_frame(grid[[*keys,"k"]])
        mass=agg.reindex(idx).fillna(0.).to_numpy()
        total=mass.reshape(-1,6).sum(axis=1).repeat(6)
        prob=(mass+strength*prob)/(total+strength)
    return prob.reshape(-1,6)


def classifier(train,columns,y):
    m=CatBoostClassifier(loss_function="MultiClass" if y=="k" else "Logloss",**CONFIG)
    keep=train[y].notna()
    m.fit(train.loc[keep,columns],train.loc[keep,y].astype(int),
          sample_weight=prior.sample_weights(train[keep]))
    return m


def race_prob(model,inputs):
    raw=model.predict_proba(inputs);full=np.zeros((len(raw),6))
    full[:,np.asarray(model.classes_).astype(int)]=raw
    np.testing.assert_allclose(full.sum(axis=1),1.,atol=1e-10)
    return full


def predict_values(P,reach,dir_cond,cash_f,cash_i,scale):
    prob_reach=np.sum(P*reach,axis=1)
    prob_fav=(P*reach*dir_cond).sum(axis=1)
    return dict(p_follow=np.divide(prob_fav,prob_reach,out=np.full(len(P),.5),where=prob_reach>0),
                p_reach=prob_reach.clip(0.,1.),ev_follow=(P*cash_f).sum(axis=1)*scale,
                ev_invert=(P*cash_i).sum(axis=1)*scale)


def fit_week(rows,static,w):
    start,stop=w["test_start_idx"],w["test_stop"]
    train=rows.iloc[:w["train_stop"]]; test=rows.iloc[start:stop]
    mature=train[train.k>=0]
    assert mature.race_maturity_ns.max()<test.signal_ns.min()
    grid=test[["base","session"]].iloc[np.arange(len(test)).repeat(6)].reset_index(drop=True)
    grid["k"]=np.tile(np.arange(6),len(test))
    freq=prior_probs(mature,grid)
    cf=conditional(mature,grid,"cash_f");ci=conditional(mature,grid,"cash_i")
    reach=conditional(mature,grid,"reach");direction=conditional(mature,grid,"direction")
    reach[:,[0,1,3,4]]=1.;reach[:,5]=0.
    direction[:,[0,3]]=1.;direction[:,[1,4]]=0.
    other=[*static,"external"]
    with_p=classifier(mature,other,"k"); no_p=classifier(mature,static,"k")
    raw_with=race_prob(with_p,test[other]); raw_without=race_prob(no_p,test[static])
    direct=classifier(train,other,"direction");direct_reach=classifier(train,other,"reach")
    cash=CatBoostRegressor(loss_function="MultiRMSE",**CONFIG)
    valid=train.cash_f.notna()&train.cash_i.notna()
    cash.fit(train.loc[valid,other],train.loc[valid,["cash_f","cash_i"]],sample_weight=prior.sample_weights(train[valid]))
    direct_money=cash.predict(test[other])*test.scale.to_numpy()[:,None]
    common=dict(origin_id=test.origin_id.to_numpy(),fold=w["test_start"],fold_id=w["fold_id"],
                p_break=test.external.to_numpy(),p_break_external=test.external.to_numpy())
    predictions=[pd.DataFrame(dict(**common,variant="race_direct",p_follow=direct.predict_proba(test[other])[:,1],
                      p_reach=direct_reach.predict_proba(test[other])[:,1],ev_follow=direct_money[:,0],ev_invert=direct_money[:,1]))]
    details=test[["origin_id","k"]].copy()
    idx=np.arange(len(test)); scale=test.scale.to_numpy()
    for label,P in [("prior",freq),("tree",raw_with),("without_break",raw_without)]:
        estimate=predict_values(P,reach,direction,cf,ci,scale)
        predictions.append(pd.DataFrame(dict(**common,variant="race_"+label,**estimate)))
        for c in range(6):details[f"p_{label}_{c}"]=P[:,c]
    for c in range(6):
        details[f"ev_f_{c}"]=scale*cf[:,c]
        details[f"ev_i_{c}"]=scale*ci[:,c]
        details[f"reach_{c}"]=reach[:,c]
        details[f"follow_if_reached_{c}"]=direction[:,c]
    real=test.k.to_numpy()
    details["oracle_f"]=np.where(real>=0,scale*cf[idx,real.clip(min=0)],np.nan)
    details["oracle_i"]=np.where(real>=0,scale*ci[idx,real.clip(min=0)],np.nan)
    if w["fold_id"] in [0,43]:
        for label,model in [("race_tree",with_p),("race_without_break",no_p),("direct_dir",direct)]:
            model.save_model(str(HERE/(w["test_start"]+"_"+label+".cbm")))
    return pd.concat(predictions,ignore_index=True),details


def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=int,default=0);p.add_argument("--stop",type=int,default=44)
    args=p.parse_args()
    pack=np.load(DATA/"arrays.npz")
    names=json.loads((DATA/"schema.json").read_text())["static_names"]
    d=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","scale","family","session_bucket","signal_ns"])
    race=pd.read_parquet(DATA/"race_labels.parquet")
    np.testing.assert_array_equal(d.origin_id,race.origin_id)
    d=pd.concat([d,pd.DataFrame(pack["static"],columns=names)],axis=1)
    d["base"]=d.scale.astype(int).astype(str)+"/"+d.family;d["session"]=d.session_bucket
    d["reach"]=pack["y_reach"][:,1];d["direction"]=pack["y_dir"][:,1];d["k"]=race.race_class.to_numpy()
    d["cash_f"]=np.clip(pack["cash_follow"]/d.scale,-6,6);d["cash_i"]=np.clip(pack["cash_invert"]/d.scale,-6,6)
    d["external"]=pack["p_break"];d["race_maturity_ns"]=race.race_maturity_ns
    folds=json.loads((DATA/"folds.json").read_text());(HERE/"weekly").mkdir(exist_ok=True)
    with threadpool_limits(1):
        for w in folds[args.start:args.stop]:
            prefix=HERE/"weekly"/w["test_start"]
            pred=prefix.with_suffix(".parquet");detail=prefix.with_suffix(".details")
            if pred.exists() and detail.exists(): continue
            result,aux=fit_week(d,names,w)
            aux.to_parquet(detail,index=False);result.to_parquet(pred,index=False)
            if (w["fold_id"]+1)%4==0:print("race",w["fold_id"]+1,"/44",flush=True)
    if all((HERE/"weekly"/(w["test_start"]+".parquet")).exists() for w in folds):
        for suffix,out in [(".parquet","predictions.parquet"),(".details","conditional.parquet")]:
            pd.concat([pd.read_parquet(HERE/"weekly"/(w["test_start"]+suffix)) for w in folds],
                      ignore_index=True).to_parquet(HERE/out,index=False)


if __name__=="__main__":main()
