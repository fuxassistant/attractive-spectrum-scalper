"""Swap only the opportunity and side targets in the existing fast LSTM/SSD comparison."""
import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from labels import HERE,RUN,DATA
sys.path.insert(0,str(RUN/"small_models"))
import study


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--models",nargs="+",choices=["lstm","ssd"],default=["lstm","ssd"])
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data=study.data(DATA)
    labels=pd.read_parquet(HERE/"labels.parquet")
    np.testing.assert_array_equal(labels.origin_id,data["ids"])
    risk=np.load(RUN/"small_models/early_risk.npz")
    np.testing.assert_array_equal(risk["origin_id"],data["ids"])
    data["p"]=risk["p"]
    data["v"][:,0]=labels.live_reach
    data["v"][:,1]=risk["y"]
    data["v"][:,2]=labels.live_dir
    data["mask_index"]=json.loads((DATA/"schema.json").read_text())["channels"].index("observed")
    stamp=pd.read_parquet(DATA/"meta.parquet",columns=["signal_ns"]).signal_ns.to_numpy()
    for fold in data["folds"]:
        assert labels.live_maturity_ns.iloc[:fold["train_stop"]].max()<stamp[fold["test_start_idx"]]
    for mode in args.models:
        dest=HERE/"trained"/mode
        if (dest/"predictions.parquet").exists():
            continue
        study.run(data,mode,True,dest)


if __name__=="__main__":main()
