"""Independent chance labels and model heads from original raw tensors and held prices."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "teacher_audit"))
from weights import Inputs, NAMES


def main():
    torch.set_num_threads(1)
    x=Inputs()
    cash=pd.read_parquet(HERE/"marks.parquet").set_index("origin_id").loc[x.ids]
    old=pd.read_parquet(HERE.parent/"labels.parquet").set_index("origin_id").loc[x.ids]
    signs=pd.read_parquet(HERE.parents[1]/"small_bricks/meta.parquet",columns=["side","origin_id"]).set_index("origin_id").loc[x.ids].side
    valid=cash.inverse.notna()&old.follow_5.notna()
    # The two same-side liquidations differ by the change in the executable book side.
    expected=np.where(signs==1,cash.ask_at_follow-cash.ask_at_inverse,cash.bid_at_inverse-cash.bid_at_follow)
    np.testing.assert_allclose((cash.inverse-old.opp_5)[valid],expected[valid],rtol=0,atol=1e-9)
    same=(old.exit_5==cash.exit_inv)&valid
    np.testing.assert_allclose(old.opp_5[same],cash.inverse[same],rtol=0,atol=1e-9)
    rows=[];all_test=x.ids[x.stop:]
    for arch in ["lstm","ssd"]:
        folder=HERE/"models"/arch
        p=pd.read_parquet(folder/"predictions.parquet").set_index("origin_id",verify_integrity=True)
        np.testing.assert_array_equal(p.index,all_test)
        assert len(p)==691672
        for j in [0,21,43]:
            f=x.folds[j];start=f["test_start_idx"];end=f["test_stop"]
            net=x.model(arch)
            net.load_state_dict(torch.load(folder/f"fold{j}.pt",map_location="cpu",weights_only=True)["network"])
            net.eval()
            error=0.
            with torch.inference_mode():
                for i in range(start,end,512):
                    ix=np.arange(i,min(end,i+512))
                    event,side,cash_pred=net(*x.input(ix,False));cash_pred=cash_pred*3
                    got=torch.column_stack([event.sigmoid(),side.sigmoid(),cash_pred[:,0]-cash_pred[:,1],
                                                          cash_pred[:,2]-cash_pred[:,3]]).numpy()
                    ref=p.loc[x.ids[ix],NAMES].to_numpy()
                    np.testing.assert_allclose(got,ref,rtol=3e-5,atol=5e-6)
                    error=max(error,float(np.abs(got-ref).max()))
            rows.append(dict(arch=arch,fold=j,rows=end-start,max_abs_error=error))
    pd.DataFrame(rows).to_csv(HERE/"replayed.csv",index=False)
    result=dict(native_cash_differences=int(valid.sum()),identical_two_fills_when_clocks_match=int(same.sum()),
                forecasts_per_arch=len(all_test),readouts_reproduced=sum(r["rows"]*5 for r in rows),
                absolute_max_error=max(r["max_abs_error"] for r in rows))
    (HERE/"verification.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
