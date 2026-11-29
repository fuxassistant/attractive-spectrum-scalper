"""Weekly nonlinear tabular controls with a single paired change to the direction head."""
from pathlib import Path
import argparse
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
sys.path.insert(0,str(DATA))
from build import build_frame,targets,prior,make_folds

CFG=dict(max_iter=40,max_leaf_nodes=7,min_samples_leaf=50,learning_rate=.065,l2_regularization=8.,
         max_bins=63,early_stopping=False,random_state=117)


def fit(y, x, indices, rows, binary):
    selected=indices[np.isfinite(y[indices])]
    values=y[selected]
    estimator=HistGradientBoostingClassifier(**CFG) if binary else HistGradientBoostingRegressor(**CFG)
    assert not binary or np.unique(values).size==2
    w=prior.sample_weights(rows.iloc[selected])
    estimator.fit(x[selected],values,sample_weight=w)
    return estimator


def train(inputs,tail=0):
    rows,fields=build_frame()
    labels=targets(rows)
    folds,weeks,_=make_folds(rows)
    x=rows[fields["C"] if inputs=="static" else fields["CT"]].to_numpy(np.float32)
    p=np.full(len(rows),np.nan,np.float32)
    dest=HERE/"weekly"/inputs;dest.mkdir(parents=True,exist_ok=True)
    oldx=rows[fields["CT"]].to_numpy(np.float32)
    cdir=labels["y_dir"][:,1];reach=labels["y_reach"][:,1]
    scale=rows.scale.to_numpy()
    fc=np.clip(labels["cash_follow"]/scale,-6,6)
    ic=np.clip(labels["cash_invert"]/scale,-6,6)
    with threadpool_limits(1):
        for week in weeks:
            a,b=week["test_start_idx"],week["test_stop"]
            if not week["train_stop"]: continue
            path=DATA/"break_models"/(week["test_start"]+".joblib")
            while not path.is_file(): time.sleep(2)
            # A file can be visible while the producing process finishes its compressed write.
            for retry in range(4):
                try:
                    ex=joblib.load(path)
                    break
                except (EOFError,ValueError):
                    if retry==3: raise
                    time.sleep(1)
            p[a:b]=ex.predict_proba(oldx[a:b])[:,1]
            fold_id=week["fold_id"]
            if fold_id<0: continue
            if tail and fold_id < len(folds)-tail: continue
            out_path=dest/(week["test_start"]+".parquet")
            if out_path.exists():
                continue
            train_ix=np.arange(week["train_stop"])
            # Concatenate only the available prefix for the probability head.
            xp=np.column_stack([x[:b],p[:b]])
            m_dir=fit(cdir,x,train_ix,rows,True); m_dp=fit(cdir,xp,train_ix,rows,True)
            m_reach=fit(reach,x,train_ix,rows,True)
            m_f=fit(fc,x,train_ix,rows,False); m_i=fit(ic,x,train_ix,rows,False)
            base=pd.DataFrame(dict(origin_id=rows.origin_id.iloc[a:b],fold=week["test_start"],fold_id=fold_id,
                    p_reach=m_reach.predict_proba(x[a:b])[:,1],p_break=p[a:b],p_break_external=p[a:b],
                    ev_follow=m_f.predict(x[a:b])*scale[a:b],ev_invert=m_i.predict(x[a:b])*scale[a:b]))
            plus=base.assign(p_follow=m_dp.predict_proba(xp[a:b])[:,1],variant=inputs+"_break")
            ordinary=base.assign(p_follow=m_dir.predict_proba(x[a:b])[:,1],variant=inputs)
            temp=out_path.with_suffix(".part")
            pd.concat([ordinary,plus],ignore_index=True).to_parquet(temp,index=False)
            temp.replace(out_path)
            if fold_id in [0,len(folds)-1]:
                joblib.dump(dict(xcols=(fields["C"] if inputs=="static" else fields["CT"]),direction=m_dir,
                          direction_p=m_dp,reach=m_reach,ev_follow=m_f,ev_invert=m_i),dest/(week["test_start"]+".joblib"),compress=2)
            if (fold_id+1)%4==0: print(inputs,fold_id+1,"/",len(folds),flush=True)
    if tail:
        return
    frames=[pd.read_parquet(dest/(w["test_start"]+".parquet")) for w in folds]
    result=pd.concat(frames,ignore_index=True)
    assert result.groupby("variant").origin_id.nunique().eq(len(rows)-folds[0]["train_stop"]).all()
    result.to_parquet(HERE/("predictions_"+inputs+".parquet"),index=False)
    if (HERE/"predictions_static.parquet").exists() and (HERE/"predictions_blocks.parquet").exists():
        pd.concat([pd.read_parquet(HERE/("predictions_"+v+".parquet")) for v in ["static","blocks"]],
                  ignore_index=True).to_parquet(HERE/"predictions.parquet",index=False)


if __name__=="__main__":
    opt=argparse.ArgumentParser();opt.add_argument("--inputs",choices=["static","blocks","all"],default="all")
    opt.add_argument("--tail",type=int,default=0)
    args=opt.parse_args();arg=args.inputs
    for name in (["static","blocks"] if arg=="all" else [arg]):
        train(name,args.tail)
