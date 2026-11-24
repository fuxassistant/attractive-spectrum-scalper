"""Read saved, past-only fitted weights and rerun held-forward predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import online

HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    t,ids,folds=online.get_data()
    receipts=[]
    for file in sorted((HERE/"trained").glob("*/predictions.parquet")):
        archive=pd.read_parquet(file)
        assert len(archive)==len(ids)-folds[0]["train_stop"]
        assert archive.origin_id.is_unique and archive.fold_id.nunique()==44
        for j in [0,21,43]:
            f=folds[j]
            saved=torch.load(file.parent/f"fold{j}.pt",weights_only=True,map_location="cpu")
            net=online.Net([t[k].shape[-1] for k in ["m","b","c"]])
            net.load_state_dict(saved["weights"])
            # Preserve the exact batch geometry of the original callback.
            idx=np.arange(f["test_start_idx"],f["test_stop"])
            found=online.score(net,t,idx,ids,j,saved["config"])
            original=archive[archive.fold_id.eq(j)]
            np.testing.assert_array_equal(found.origin_id,original.origin_id)
            cols=found.columns.difference(["origin_id","fold_id"])
            diff=np.nanmax(np.abs(found[cols].to_numpy()-original[cols].to_numpy()))
            np.testing.assert_allclose(found[cols],original[cols],atol=2e-6,rtol=1e-6,equal_nan=True)
            receipts.append(dict(variant=file.parent.name,fold_id=j,rows=len(found),max_diff=float(diff)))
    (HERE/"reproduction.json").write_text(json.dumps(receipts,indent=2))
    print(len(receipts),"checkpoint replays",flush=True)


if __name__=="__main__": main()
