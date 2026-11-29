"""Re-fit the primary September weights and check learned tree contents and published forecasts."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import model


def main():
    out=model.OUT
    for folder in (out,out/"reaction"):
        receipt=json.loads((folder/"model_receipt.json").read_text())
        for filename,digest in receipt["hashes"].items():
            assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==digest
    history=pd.read_parquet(out/"origins.parquet")
    forward=pd.read_parquet(out/"forward.parquet")
    cash=history.close_cash-history.hold_cash
    cutoff=int(forward.signal_ns.min())
    train=history.loc[history.eligible & cash.notna() & (history.entry_ns+model.MATURITY_NS<cutoff)].reset_index(drop=True)
    y=(train.close_cash-train.hold_cash).to_numpy()
    train["week"]=pd.to_datetime(train.signal_ns,unit="ns",utc=True).dt.strftime("%G-%V")
    target=forward[forward.eligible]
    published=pd.read_parquet(out/"forward_predictions.parquet").set_index("origin_id").loc[target.origin_id]
    fitted=joblib.load(out/"model_frozen.joblib")
    trees=0
    for name,fields in model.SETS.items():
        cols,old=fitted[name]
        assert cols==fields
        if name=="intercept":
            assert old==y.mean()
            continue
        labels=y.copy()
        if name=="shuffle":
            rng=np.random.default_rng(3202+44)
            for ids in train.groupby(["week","side"]).indices.values():
                labels[ids]=rng.permutation(y[ids])
        fitted_now=HistGradientBoostingRegressor(**model.PARAMS).fit(train[fields].to_numpy(float),labels)
        np.testing.assert_array_equal(fitted_now._baseline_prediction,old._baseline_prediction)
        for first,second in zip(fitted_now._bin_mapper.bin_thresholds_,old._bin_mapper.bin_thresholds_,strict=True):
            np.testing.assert_array_equal(first,second)
        for a,b in zip(fitted_now._predictors,old._predictors,strict=True):
            for tree,stored_tree in zip(a,b,strict=True):
                np.testing.assert_array_equal(tree.nodes,stored_tree.nodes)
                trees+=1
        preds=fitted_now.predict(target[fields].to_numpy(float))
        np.testing.assert_array_equal(preds,published[f"score_{name}"])
    digests={key:hashlib.sha256((out/key).read_bytes()).hexdigest() for key in
             ["origins.parquet","predictions.parquet","forward_predictions.parquet","model_frozen.joblib"]}
    initial={"predictions.parquet":"212adda91b01","forward_predictions.parquet":"c3e5ee0a8e52"}
    assert all(digests[name].startswith(prefix) for name,prefix in initial.items())
    value=dict(frozen_cutoff=cutoff,known_train=len(train),checked_tree_structures=trees,
               forward_decisions=len(target),hashes_final=digests,forecast_prefix_before_final_retrain=initial,
               original_source_hash_prefix="710d71a7be92",previous_joblib_prefix="3ee73b361a09")
    (out/"reproduction.json").write_text(json.dumps(value,indent=2),encoding="utf-8")
    print(trees,"trees and",len(target),"forward contacts verified")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
