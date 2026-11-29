"""Whole-week out-of-fold reversal teacher on the separate small-brick opportunity population."""
import json
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"small_bricks"
NS=10**9


def early_labels(frame):
    seconds=frame.scale.map({.5:10,1.:30,1.5:60})
    if seconds.isna().any():raise ValueError("Unsupported Renko early deadline")
    deadline=frame.signal_ns.to_numpy()+seconds.to_numpy(np.int64)*NS
    flip=frame.flip_ns.to_numpy()
    event=(flip>=frame.signal_ns.to_numpy())&(flip<=deadline)&(flip<=frame.support_end_ns.to_numpy())
    complete=deadline<=frame.support_end_ns.to_numpy()
    y=np.where(event,1.,np.where(complete,0.,np.nan)).astype(np.float32)
    maturity=np.where(event,flip,np.where(complete,deadline,-1))
    return y,maturity


def fit(folder,destination,early):
    frame=pd.read_parquet(folder/"meta.parquet")
    a=np.load(folder/"arrays.npz")
    np.testing.assert_array_equal(frame.origin_id,a["origin_id"])
    t=frame.signal_ns.to_numpy()
    assert np.all(np.diff(t)>=0)
    seq=a["seq"];local=a["static"]
    fields=np.empty((len(seq),local.shape[1]+3*seq.shape[2]),dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        for begin in range(0,len(seq),8192):
            ix=slice(begin,min(begin+8192,len(seq)))
            chunk=seq[ix]
            fields[ix]=np.column_stack((local[ix],chunk[:,-1,:],np.nanmean(chunk[:,-4:,:],axis=1),
                                        np.nanmean(chunk,axis=1)))
    del seq,local
    if early:y,mat=early_labels(frame)
    else:y,mat=a["y_break"].reshape(-1),frame.label_available_ns.to_numpy()
    folds=json.loads((folder/"folds.json").read_text())
    start=folds[0]["test_start_idx"]
    october=pd.to_datetime(frame.date.iloc[:start]).dt.to_period("W-SUN").astype(str).to_numpy()
    boundary=np.r_[0,np.flatnonzero(october[1:]!=october[:-1])+1,start]
    split=[(int(np.searchsorted(t,t[lo]-31*60*NS)),lo,hi) for lo,hi in zip(boundary[:-1],boundary[1:])]
    split.extend((w["train_stop"],w["test_start_idx"],w["test_stop"]) for w in folds)
    risk=np.full(len(y),np.nan,np.float32); receipts=[]
    with threadpool_limits(1):
        for j,(cut,lo,hi) in enumerate(split):
            available=np.flatnonzero(np.isfinite(y[:cut])&(mat[:cut]>=0)&(mat[:cut]<t[lo]))
            if len(available)<100 or np.unique(y[available]).size<2:
                receipts.append(dict(test_start=lo,test_stop=hi,trained=0));continue
            if len(available)>24576:
                available=np.sort(np.random.default_rng(3009+j).choice(available,24576,replace=False))
            model=HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=7,min_samples_leaf=60,
                learning_rate=.09,l2_regularization=5,early_stopping=False,random_state=502)
            model.fit(fields[available],y[available].astype(int))
            risk[lo:hi]=model.predict_proba(fields[lo:hi])[:,1]
            receipts.append(dict(test_start=lo,test_stop=hi,trained=len(available),
                latest_label=int(mat[available].max()),first_signal=int(t[lo])))
            if j%8==0:print("aux",j,len(available),hi-lo,flush=True)
    assert np.isfinite(risk[start:]).all()
    destination.mkdir(parents=True,exist_ok=True)
    name="early_risk" if early else "risk"
    np.savez_compressed(destination/(name+".npz"),p=risk,y=y,origin_id=frame.origin_id.to_numpy())
    pd.DataFrame(receipts).to_csv(destination/(name+"_receipts.csv"),index=False)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--folder",type=Path,default=DATA)
    args.add_argument("--output",type=Path,default=HERE)
    args.add_argument("--early",action="store_true")
    options=args.parse_args()
    fit(options.folder,options.output,options.early)
