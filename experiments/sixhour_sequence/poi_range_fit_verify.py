"""Cross-check the same baseline in two independently constructed event feature tables."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT


def run():
    schemes=["poi_range_prints","poi_range_depth_model"]
    rows=[]
    for prefix in schemes:
        preds=pd.read_parquet(OUT/(prefix+"_predictions.parquet"))
        folds=pd.read_csv(OUT/(prefix+"_folds.csv"))
        assert (folds.train_last_exit<folds.first_test).all()
        assert not preds.duplicated(["id","model"]).any()
        assert preds.p.between(0,1).all()
        assert (preds.allow==preds.p.le(preds.cut)).all()
        rows.append(preds[preds.model.eq("clock")].set_index("id").sort_index())
    a,b=rows
    assert a.index.equals(b.index)
    for c in ["signal","expiry","endX","status","allow"]:
        np.testing.assert_array_equal(a[c],b[c])
    for c in ["score","minutes","p","cut","pnlX"]:
        np.testing.assert_allclose(a[c],b[c],rtol=1e-9,atol=1e-10,equal_nan=True)
    masked=pd.read_parquet(OUT/"poi_range_depth_all.parquet")
    assert masked.bid_queue.ge(0).all() and masked.ask_queue.ge(0).all()
    calibration=masked.day.lt("2026-06-01")
    threshold=masked.loc[calibration,"asymmetry"].quantile(.75)
    assert (masked.allow==masked.asymmetry.le(threshold)).all()
    (OUT/"poi_range_fit_verification.json").write_text(json.dumps(dict(
        identical_controls=len(a),baseline_max_probability_delta=float((a.p-b.p).abs().max()),
        both_calibrators_train_on_prior_matured_outcomes=True,depth_rows=len(masked),prior_threshold=float(threshold))),
        encoding="utf8")


if __name__=="__main__":run()
