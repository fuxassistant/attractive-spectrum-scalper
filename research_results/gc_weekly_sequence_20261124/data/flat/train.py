"""Repeat every causal reversal model unchanged except the weights in its training loss."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;DATA=HERE.parent
sys.path.insert(0,str(DATA))
from build import build_frame,prior,sha
from weight_profile import weighting


def recalibrate(p,d,weeks):
    result=np.full(len(d),np.nan)
    for w in weeks.itertuples():
        if not w.scored: continue
        start,stop=w.test_start_idx,w.test_stop
        threshold=d.signal_ns.iat[start]-28*24*3600*10**9
        train_idx=np.flatnonzero((d.index<w.train_stop)&(d.signal_ns>=threshold)&np.isfinite(p)&d.y.notna())
        ref=d.iloc[train_idx];test=d.iloc[start:stop]
        for key,g in test.groupby(["scale","family"]):
            recent=ref[(ref.scale==key[0])&(ref.family==key[1])]
            logits=logit(np.clip(p[recent.index].astype(float),1e-5,1-1e-5)); actual=recent.y.to_numpy()
            offset=0.
            for _ in range(6):
                q=expit(logits+offset)
                offset=np.clip(offset+(np.sum(actual-q)-10*offset)/(np.sum(q*(1-q))+10),-2,2)
            result[g.index]=expit(logit(np.clip(p[g.index],1e-5,1-1e-5))+offset)
    return result


def evaluate(d):
    ledger=pd.read_parquet(DATA.parent/"evaluation/ledger.parquet",columns=["origin_id","common"])
    outer=d.merge(ledger,on="origin_id",validate="one_to_one")
    summary=[]
    for scope,pool in [("all_fixed",outer),("common",outer[outer.common])]:
        g0=pool[pool.y.notna()]
        for fold,g in [("all",g0),*[(str(f),g) for f,g in g0.groupby("fold_id")]]:
            for scheme in ["each_slot","each_date","each_date_then_mechanic"]:
                weights=weighting(g,scheme)
                for name in ["p_balanced","p_balanced_recent","p_flat","p_flat_recent"]:
                    score=g[name].to_numpy();y=g.y.to_numpy()
                    summary.append(dict(scope=scope,fold=fold,weight=scheme,head=name,n=len(g),
                           mean_y=np.average(y,weights=weights),mean_p=np.average(score,weights=weights),
                           auc=roc_auc_score(y,score,sample_weight=weights) if np.unique(y).size==2 else np.nan,
                           brier=np.average((y-score)**2,weights=weights),
                           logloss=np.average(-y*np.log(score)-(1-y)*np.log(1-score),weights=weights)))
    output=pd.DataFrame(summary);output.to_csv(HERE/"scores.csv",index=False)
    print(output[(output.fold=="all")&(output.scope=="all_fixed")].round(5).to_string(index=False),flush=True)


def main():
    rows,groups=build_frame();z=np.load(DATA/"arrays.npz")
    np.testing.assert_array_equal(rows.origin_id,z["origin_id"])
    y=z["y_break"]; balanced=z["p_break"]
    x=rows[groups["CT"]].to_numpy(np.float32)
    key="models";(HERE/key).mkdir(exist_ok=True)
    weeks=pd.read_csv(DATA/"break_oof_weeks.csv")
    p=np.full(len(rows),np.nan,np.float32);check=0
    meta=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","scale","family","fold_id","signal_ns"])
    meta["y"]=y;meta["p_balanced"]=balanced
    source=pd.concat([pd.read_parquet(DATA/file) for file in ["break_calibrated_warmup.parquet","break_calibrated.parquet"]])
    meta["p_balanced_recent"]=source.set_index("origin_id").loc[meta.origin_id,"p_recent"].to_numpy()
    published=["origin_id","fold_id","date","p_flat","p_flat_recent","p_balanced","p_balanced_recent"]
    with threadpool_limits(1):
        for i,w in enumerate(weeks.itertuples()):
            if not w.scored:continue
            a,b=w.test_start_idx,w.test_stop
            tr=np.flatnonzero(np.isfinite(y[:w.train_stop]))
            assert tr.size==w.train_known and rows.label_available_ns.iloc[tr].max()<rows.signal_ns.iat[a]
            filename=HERE/key/(w.test_start+".joblib")
            if filename.exists():
                model=joblib.load(filename)
            else:
                model=HistGradientBoostingClassifier(**prior.SETTINGS)
                model.fit(x[tr],y[tr],sample_weight=np.ones(len(tr),dtype=float))
                temp=filename.with_suffix(".part");joblib.dump(model,temp,compress=2);temp.replace(filename)
            p[a:b]=model.predict_proba(x[a:b])[:,1].astype(np.float32)
            if w.fold_id in (0,43):
                same=HistGradientBoostingClassifier(**prior.SETTINGS)
                same.fit(x[tr],y[tr],sample_weight=prior.sample_weights(rows.iloc[tr]))
                np.testing.assert_array_equal(same.predict_proba(x[a:b])[:,1].astype(np.float32),balanced[a:b])
                check+=b-a
            if (i+1)%5==0:
                prefix=meta.iloc[:b].copy()
                prefix["p_flat"]=p[:b]
                prefix["p_flat_recent"]=recalibrate(p[:b],prefix,weeks.iloc[:i+1])
                temp=HERE/"break_flat_prefix.part"
                prefix[published].to_parquet(temp,index=False);temp.replace(HERE/"break_flat_prefix.parquet")
                print("flat",i+1,"/",len(weeks),flush=True)
    assert np.array_equal(np.isfinite(p),np.isfinite(balanced))
    meta["p_flat"]=p
    meta["p_flat_recent"]=recalibrate(p,meta,weeks)
    np.testing.assert_allclose(recalibrate(balanced,meta,weeks),meta.p_balanced_recent,equal_nan=True,rtol=1e-6,atol=1e-7)
    full_temp=HERE/"break_flat.staged"
    meta[published].to_parquet(full_temp,index=False)
    full_temp.replace(HERE/"break_flat.parquet")
    evaluate(meta)
    (HERE/"verification.json").write_text(json.dumps(dict(rows=len(rows),folds=44,n_scored=int(np.isfinite(p).sum()),
        balanced_refitted_exact=check,predictor_columns=len(groups["CT"]),input_sha256=sha(DATA/"arrays.npz"),
        settings=prior.SETTINGS),indent=2),encoding="utf-8")


if __name__=="__main__":main()
