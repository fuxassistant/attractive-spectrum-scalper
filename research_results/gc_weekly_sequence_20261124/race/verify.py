"""Reconstruct all weekly mixtures, evaluate chronological event classification and paired cash."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"


def risk_control(frame,act):
    known=frame.follow.notna() & frame.opp.notna()
    g=frame.loc[known].copy()
    action=act[known.to_numpy()]
    g["cash"]=np.select([action==1,action==-1],[g.follow,g.opp],default=0.)
    g["f"]=action==1;g["i"]=action==-1
    rates=g.groupby(["date","session_bucket","base","side"])[["f","i"]].transform("mean")
    g["null"]=rates.f*g.follow+rates.i*g.opp
    week=g.groupby("week")[["cash","null"]].sum()
    d=week.cash-week.null
    rng=np.random.default_rng(3359);n=len(d)
    idx=(rng.integers(n,size=(4000,(n+3)//4))[:,:,None]+np.arange(4))%n
    boot=d.to_numpy()[idx.reshape(len(idx),-1)[:,:n]].sum(axis=1)
    equity=np.r_[0.,g.cash.cumsum().to_numpy()]
    return dict(slots=len(frame),known=len(g),traded=int((act!=0).sum()),known_traded=int((action!=0).sum()),
                net=g.cash.sum(),matched_null=g.null.sum(),above_null=d.sum(),
                delta_lo=np.quantile(boot,.025),delta_hi=np.quantile(boot,.975),
                gross_win=g.cash.clip(lower=0).sum(),gross_loss=-g.cash.clip(upper=0).sum(),
                max_closed_drawdown=np.max(np.maximum.accumulate(equity)-equity),positive_weeks=week.cash.gt(0).sum(),
                pos_delta_weeks=d.gt(0).sum(),weeks=len(week),minus_best_week=week.cash.sum()-week.cash.max())


def act(cf,ci,how,frame):
    side=np.where(cf>=ci,1,-1)
    if how=="cash_positive":return np.where(np.maximum(cf,ci)>0,side,0)
    if how=="cash_always":return side
    # Retrospective matched-coverage contrast; see which potential deals rank high.
    score=pd.Series(np.maximum(cf,ci),index=frame.index)
    group=[frame[k] for k in ["date","base","session_bucket"]]
    rank=score.groupby(group).rank(method="first",ascending=False)
    n=score.groupby(group).transform("size")
    return np.where(rank<=(n+1)//2,side,0)


def classification(g,score,period):
    h=g[g.k>=0]
    P=h[[f"p_{score}_{k}" for k in range(6)]].to_numpy()
    y=h.k.to_numpy(int); Y=np.eye(6)[y]
    first=(y==0)|(y==3)
    flip=y==2
    return dict(score=score,period=period,n=len(y),top1=np.mean(P.argmax(axis=1)==y),
                multiclass_brier=np.mean(np.sum((P-Y)**2,axis=1)),
                cross_entropy=np.mean(-np.log(np.maximum(P[np.arange(len(y)),y],1e-12))),
                favourable_first_auc=roc_auc_score(first,P[:,0]+P[:,3]) if np.unique(first).size>1 else np.nan,
                flip_first_auc=roc_auc_score(flip,P[:,2]) if np.unique(flip).size>1 else np.nan)


def main():
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet")
    pred=pd.read_parquet(HERE/"predictions.parquet"); mixture=pd.read_parquet(HERE/"conditional.parquet")
    merged=ledger.merge(mixture,on="origin_id",validate="one_to_one")
    n=len(merged); assert n==44200 and merged.common.sum()==21391
    receipt=dict(rows=n,common_rows=int(merged.common.sum()),matched_mixtures=0,checkpoint_predictions=0)
    cf=merged[[f"ev_f_{k}" for k in range(6)]].to_numpy()
    ci=merged[[f"ev_i_{k}" for k in range(6)]].to_numpy()
    reach=merged[[f"reach_{k}" for k in range(6)]].to_numpy()
    cond=merged[[f"follow_if_reached_{k}" for k in range(6)]].to_numpy()
    classes=[]
    for score in ["prior","tree","without_break"]:
        reference=pred[pred.variant.eq("race_"+score)].set_index("origin_id").loc[merged.origin_id]
        P=merged[[f"p_{score}_{k}" for k in range(6)]].to_numpy()
        np.testing.assert_allclose(P.sum(axis=1),1.,atol=1e-10)
        assert np.array_equal(P[:,3],np.zeros(n))
        np.testing.assert_allclose(reference.ev_follow,np.sum(P*cf,axis=1))
        np.testing.assert_allclose(reference.ev_invert,np.sum(P*ci,axis=1))
        np.testing.assert_allclose(reference.p_reach,np.sum(P*reach,axis=1))
        np.testing.assert_allclose(reference.p_follow,np.sum(P*reach*cond,axis=1)/reference.p_reach)
        receipt["matched_mixtures"]+=n
        groups=[("all_fixed",merged),("common",merged[merged.common]),
                *[(str(s),g) for s,g in merged.groupby("scale")],*merged.groupby("week")]
        classes.extend(classification(h,score,key) for key,h in groups)
    pd.DataFrame(classes).to_csv(HERE/"race_skill.csv",index=False)
    common=merged[merged.common].sort_values(["signal_ns","origin_id"]).reset_index(drop=True)
    results=[]
    for v,model in pred.groupby("variant"):
        decisions=model.set_index("origin_id").loc[common.origin_id]
        for how in ["cash_positive","cash_always","top_half_ex_post"]:
            action=act(decisions.ev_follow.to_numpy(),decisions.ev_invert.to_numpy(),how,common)
            results.append(dict(variant=v,policy=how,universe="all_common",**risk_control(common,action)))
            if v=="race_tree":
                known=common.k>=0
                if how!="top_half_ex_post":
                    results.append(dict(variant=v,policy=how,universe="known_race_only",**risk_control(common[known],action[known.to_numpy()])))
    known=common[common.k>=0]
    for how in ["cash_positive","cash_always"]:
        action=act(known.oracle_f.to_numpy(),known.oracle_i.to_numpy(),how,known)
        results.append(dict(variant="future_race_oracle",policy=how,universe="known_race_only",**risk_control(known,action)))
    pd.DataFrame(results).to_csv(HERE/"cash_contrast.csv",index=False)
    z=np.load(DATA/"arrays.npz");m=pd.read_parquet(DATA/"meta.parquet")
    for fold in [0,43]:
        r=m[m.fold_id==fold]
        source=pred[(pred.fold_id==fold)&pred.variant.eq("race_tree")].set_index("origin_id").loc[r.origin_id]
        basis=mixture.set_index("origin_id").loc[r.origin_id]
        df=pd.DataFrame(z["static"][r.index],columns=json.loads((DATA/"schema.json").read_text())["static_names"])
        df["external"]=z["p_break"][r.index]
        model=CatBoostClassifier().load_model(str(HERE/(source.fold.iat[0]+"_race_tree.cbm")))
        actual=model.predict_proba(df,thread_count=1)
        np.testing.assert_allclose(actual,basis[[f"p_tree_{k}" for k in model.classes_]],rtol=1e-12,atol=1e-12)
        receipt["checkpoint_predictions"]+=len(r)
    (HERE/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(pd.DataFrame(results)[["variant","policy","slots","known_traded","net","above_null","delta_lo","delta_hi"]].round(2).to_string(index=False))


if __name__=="__main__":main()
