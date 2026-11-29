"""Same small models and causal inputs; the inverse action has its own executable exit."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from train import prepare, study


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=study.data(study.DATA)
    d["mask_index"]=json.loads((study.DATA/"schema.json").read_text())["channels"].index("observed")
    m=pd.read_parquet(study.DATA/"meta.parquet",columns=["origin_id","entry_ns","signal_ns"])
    first=pd.read_parquet(HERE.parent/"labels.parquet").set_index("origin_id").loc[d["ids"]]
    second=pd.read_parquet(HERE/"marks.parquet").set_index("origin_id").loc[d["ids"]]
    np.testing.assert_array_equal(m.origin_id,d["ids"])
    early=np.load(study.HERE/"early_risk.npz")
    np.testing.assert_array_equal(early["origin_id"],d["ids"])
    d["p"]=early["p"];d["v"][:,1]=early["y"]
    prepare(d,5,first,d["local"])
    f=first.follow_5.to_numpy();i=second.inverse.to_numpy();both=np.isfinite(f)&np.isfinite(i)
    hit=np.maximum(f,i)>=1
    d["v"][:,0]=np.where(both,hit,np.nan)
    # Equal cash at two different exits gives neither side an advantage.
    d["v"][:,2]=np.where(both&hit&(f!=i),f>i,np.nan)
    d["v"][:,3:5]=np.column_stack([f,i])
    for fold in d["folds"]:
        assert m.entry_ns.iloc[:fold["train_stop"]].max()+901_000_000_000 < m.signal_ns.iat[fold["test_start_idx"]]
    for arch in ["lstm","ssd"]:
        dest=HERE/"models"/arch
        if not (dest/"fits.csv").exists():
            study.run(d,arch,True,dest)


if __name__=="__main__":
    main()
