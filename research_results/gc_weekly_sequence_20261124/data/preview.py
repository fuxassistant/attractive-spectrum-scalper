"""Publish warmup-only bundle while the consecutive OOF forecasts are being produced."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from build import HERE, OLD, build_frame, make_folds, sequences, targets


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--through",default="2025-11-24")
    parser.add_argument("--stage",choices=["initial","interim","spring","summer"],default="initial")
    options=parser.parse_args()
    choice=options.through
    rows,fields=build_frame()
    _,weeks,_=make_folds(rows)
    upto=[w for w in weeks if w["test_start"]<=choice]
    stop=upto[-1]["test_stop"]
    sub=rows.iloc[:stop]
    minutes=pd.read_parquet(OLD/"features/minutes.parquet")
    seq,_=sequences(sub,minutes[minutes.utc_date.isin(sub.utc_date.unique())])
    arrays=targets(sub)
    p=np.full(stop,np.nan,np.float32)
    with threadpool_limits(2):
        for w in upto:
            if not w["train_stop"]: continue
            path=HERE/"break_models"/(w["test_start"]+".joblib")
            model=joblib.load(path)
            first,last=w["test_start_idx"],w["test_stop"]
            p[first:last]=model.predict_proba(sub.iloc[first:last][fields["CT"]].to_numpy(np.float32))[:,1]
    arrays.update(seq=seq,static=sub[fields["C"]].to_numpy(np.float32),p_break=p)
    dest=HERE/options.stage;dest.mkdir(exist_ok=True)
    np.savez(dest/"arrays.npz",**arrays)
    pd.read_parquet(HERE/"meta.parquet").iloc[:stop].to_parquet(dest/"meta.parquet",index=False)
    folds=json.loads((HERE/"folds.json").read_text())
    (dest/"folds.json").write_text(json.dumps([w for w in folds if w["test_stop"]<=stop],indent=2))
    (dest/"schema.json").write_bytes((HERE/"schema.json").read_bytes())
    print(stop,"rows of identical initial dataset available")


if __name__=="__main__": main()
