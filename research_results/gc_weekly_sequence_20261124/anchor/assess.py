"""Cross-score every anchor's prediction on every reference label and the same native account."""
from pathlib import Path
import json
import importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

HERE=Path(__file__).resolve().parent;RUN=HERE.parent;DATA=RUN/"data"
spec=importlib.util.spec_from_file_location("prior_race_eval",RUN/"race/verify.py")
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
ANCHORS=["fill","signal_postfill","signal_full"]


def side_metric(g,key,subset):
    obs=np.isfinite(g[key])&subset
    known=g[obs]
    y=known[key];p=known.p_follow
    week=[]
    for _,w in known.groupby("week"):
        if w[key].nunique()==2:week.append(roc_auc_score(w[key],w.p_follow))
    return dict(n=len(known),auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan,
                auc_equal_week=np.mean(week),brier=np.mean((p-y)**2),predicted=p.mean(),observed=y.mean())


def main():
    z=np.load(DATA/"arrays.npz");meta=pd.read_parquet(DATA/"meta.parquet")
    native=pd.read_parquet(RUN.parent/"gc_break_risk_20261124/data/paths.parquet",columns=["origin_id","entry_mid"])
    lbl=pd.read_parquet(HERE/"labels.parquet").merge(meta[["origin_id","mid"]],on="origin_id",validate="one_to_one").merge(native,on="origin_id",validate="one_to_one")
    origin=pd.read_parquet(RUN.parent/"gc_session_trend_20261124/data/opportunities.parquet",columns=["origin_id","x_stretch"])
    geom=lbl[lbl.fold_id.ge(0)].merge(origin,on="origin_id",validate="one_to_one")
    levels=[]
    for scale,g in geom.groupby("scale"):
        for a in ANCHORS:
            k=g[a+"_race"]; known=k>=0; event=(k[known]==1)
            levels.append(dict(scale=scale,reference=a,n=int(known.sum()),strict_adverse_before_flip=int(event.sum()),
                strict_adverse_with_exact_signal_grid=int((k.eq(1)&g.x_stretch.abs().lt(1e-8)).sum()),
                grid_overshoot_only_auc=roc_auc_score(event,g.loc[known,"x_stretch"]) if event.nunique()==2 else np.nan))
    pd.DataFrame(levels).to_csv(HERE/"geometry_only.csv",index=False)
    same=lbl.mid.eq(lbl.entry_mid)
    for suffix in ["direction","reach","maturity_ns","race","race_ns"]:
        np.testing.assert_array_equal(lbl.loc[same,"fill_"+suffix],lbl.loc[same,"signal_postfill_"+suffix])
    common=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    common=common[common.common].sort_values(["signal_ns","origin_id"]).reset_index(drop=True)
    new=pd.read_parquet(HERE/"predictions.parquet"); old=pd.read_parquet(RUN/"race/predictions.parquet")
    old=old[old.variant.isin(["race_prior","race_direct","race_tree"])].copy()
    old["variant"]=old.variant.map({"race_prior":"fill_prior","race_direct":"fill_direct","race_tree":"fill_race"})
    pred=pd.concat([new,old],ignore_index=True)
    truth=common.merge(lbl[["origin_id",*[a+"_direction" for a in ANCHORS]]],on="origin_id",how="left",validate="one_to_one")
    all_known=truth[[a+"_direction" for a in ANCHORS]].notna().all(axis=1)
    assert len(truth)==21391
    results=[];cash=[];days=[]
    for v,frame in pred.groupby("variant"):
        aligned=frame.set_index("origin_id").loc[truth.origin_id].reset_index(drop=True)
        g=truth.copy()
        for field in ["p_follow","p_reach","ev_follow","ev_invert"]:g[field]=aligned[field].to_numpy()
        for ref in ANCHORS:
            for maskname,mask in [("target_known",True),("common_known",all_known)]:
                results.append(dict(variant=v,target=ref,mask=maskname,**side_metric(g,ref+"_direction",mask)))
        pf=g.p_follow.to_numpy();f=g.ev_follow.to_numpy();i=g.ev_invert.to_numpy()
        policies={"sign50":np.where(pf>=.5,1,-1),"confidence55":np.select([pf>=.55,pf<=.45],[1,-1],default=0)}
        for how in ["cash_positive","cash_always"]:policies[how]=prior.act(f,i,how,g)
        for how,act in policies.items():
            cash.append(dict(variant=v,rule=how,**prior.risk_control(g,act)))
            known=g.follow.notna().to_numpy()
            net=np.select([act==1,act==-1],[g.follow,g.opp],default=0.)
            cr=pd.DataFrame({"week":g.week,"net":np.where(known,net,0.)}).groupby("week",as_index=False).net.sum()
            cr["variant"]=v;cr["rule"]=how;days.append(cr)
    reports=pd.DataFrame(results);reports.to_csv(HERE/"cross_targets.csv",index=False)
    pd.DataFrame(cash).to_csv(HERE/"economics.csv",index=False)
    weekly=pd.concat(days);weekly.to_csv(HERE/"weekly_cash.csv",index=False)
    rng=np.random.default_rng(3157)
    paired=[]
    for rule,g in weekly.groupby("rule"):
        t=g.pivot(index="week",columns="variant",values="net"); n=len(t)
        ii=(rng.integers(n,size=(4000,(n+3)//4))[:,:,None]+np.arange(4))%n
        indices=ii.reshape(len(ii),-1)[:,:n]
        for head in ["race","direct","prior"]:
            for a,b in [("fill","signal_postfill"),("signal_postfill","signal_full"),("fill","signal_full")]:
                d=(t[b+"_"+head]-t[a+"_"+head]).to_numpy()
                boot=d[indices].sum(axis=1)
                paired.append(dict(rule=rule,head=head,old=a,new=b,net_difference=d.sum(),
                            lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),better_weeks=np.sum(d>0)))
    pd.DataFrame(paired).to_csv(HERE/"paired_changes.csv",index=False)
    checks=0;names=json.loads((DATA/"schema.json").read_text())["static_names"]
    for fid in [0,43]:
        sub=meta[meta.fold_id==fid]
        X=pd.DataFrame(z["static"][sub.index],columns=names);X["external"]=z["p_break"][sub.index]
        for a in ANCHORS[1:]:
            src=new[(new.variant==a+"_race")&(new.fold_id==fid)].set_index("origin_id").loc[sub.origin_id]
            m=CatBoostClassifier().load_model(str(HERE/(src.fold.iat[0]+"_"+a+"_race.cbm")))
            p=m.predict_proba(X,thread_count=1)
            np.testing.assert_allclose(src[[f"pclass_{int(k)}" for k in m.classes_]],p,atol=1e-12,rtol=1e-12)
            s=new[(new.variant==a+"_direct")&(new.fold_id==fid)].set_index("origin_id").loc[sub.origin_id]
            model=CatBoostClassifier().load_model(str(HERE/(src.fold.iat[0]+"_"+a+"_direct.cbm")))
            np.testing.assert_allclose(s.p_follow,model.predict_proba(X,thread_count=1)[:,1],atol=1e-12,rtol=1e-12)
            checks+=2*len(s)
    file=HERE/"verification.json"; proof=json.loads(file.read_text())
    proof.update(identical_anchor_rows=int(same.sum()),checkpoint_predictions=checks,
                 prediction_rows=len(new),common_slots=len(truth))
    file.write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(pd.DataFrame(cash).query("rule=='cash_positive'")[["variant","known_traded","net","above_null"]].round(2).to_string(index=False))


if __name__=="__main__": main()
