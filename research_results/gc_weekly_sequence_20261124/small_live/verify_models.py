"""Original versus new temporal admission and fixed-checkpoint prediction parity."""
import json
import numpy as np
import pandas as pd
import torch
from train import study, HERE, RUN, DATA


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    d=study.data(DATA)
    risk=np.load(RUN/"small_models/early_risk.npz")
    np.testing.assert_array_equal(d["ids"],risk["origin_id"])
    d["p"]=risk["p"]
    d["mask_index"]=json.loads((DATA/"schema.json").read_text())["channels"].index("observed")
    results={}
    for mode in ["lstm","ssd"]:
        old=RUN/"small_models/trained"/(mode+"_fast")
        new=HERE/"trained"/mode
        a=pd.read_csv(old/"fits.csv");b=pd.read_csv(new/"fits.csv")
        cols=["fold","train_stop","new_train","replayed","updates","test_first","test_stop"]
        pd.testing.assert_frame_equal(a[cols],b[cols])
        pred=pd.read_parquet(new/"predictions.parquet").set_index("origin_id",verify_integrity=True)
        assert len(pred)==d["folds"][-1]["test_stop"]-d["folds"][0]["test_start_idx"]
        err=0
        for k in [0,21,43]:
            checkpoint=torch.load(new/f"fold{k}.pt",map_location="cpu",weights_only=True)
            net=study.Panel(2*d["seq"].shape[-1],2*d["local"].shape[-1],mode)
            net.load_state_dict(checkpoint["network"]);net.eval()
            fold=d["folds"][k]
            ids=np.linspace(fold["test_start_idx"],fold["test_stop"]-1,63,dtype=int)
            with torch.inference_mode():
                ev,side,cash=net(*study.tensor_batch(d,ids,True))
                expected=np.column_stack([ev.sigmoid().numpy(),side.sigmoid().numpy(),
                                          (cash[:,0]-cash[:,1]).numpy()*3,(cash[:,2]-cash[:,3]).numpy()*3])
            observed=pred.loc[d["ids"][ids],["p_reach","p_break","p_follow","ev_follow","ev_invert"]].to_numpy()
            err=max(err,float(np.max(np.abs(expected-observed))))
            np.testing.assert_allclose(expected,observed,atol=1.5e-5)
        results[mode]=dict(weekly_fits_identical_to_original=44,origins=len(pred),checked_checkpoint_forecasts=189,
                          maximum_absolute_difference=err)
    (HERE/"model_checks.json").write_text(json.dumps(results,indent=2))
    print(results)


if __name__=="__main__":main()
