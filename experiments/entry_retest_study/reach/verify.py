"""Independently reconcile issued forecasts, maturities, common-row metrics and the last fit."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

DATA = Path(__file__).resolve().parents[3] / "research_results/entry_retest_study"
OUT = DATA / "reach"


def main():
    paths = pd.read_parquet(DATA/"paths.parquet").set_index("origin_id", verify_integrity=True)
    issued = pd.read_parquet(OUT/"predictions.parquet").set_index("origin_id", verify_integrity=True)
    receipt = json.loads((OUT/"receipt.json").read_text())
    frame = paths.loc[paths.decision_ns.ge(0)]
    pd.testing.assert_index_equal(issued.index, frame.index)
    found = frame.retest_ns.ge(0)
    known = found | frame.exit_base.ge(0)
    assert issued.returned.isna().equals(~known)
    assert (issued.loc[known, "returned"].astype(bool) == found[known]).all()
    assert issued.loc[found, "mature_ns"].equals(frame.loc[found, "retest_ns"])
    miss = known & ~found
    assert issued.loc[miss, "mature_ns"].equals(frame.loc[miss, "exit_base"])
    assert issued.loc[~known, "mature_ns"].eq(-1).all()
    metrics = pd.read_csv(OUT/"metrics.csv", dtype={"block": str})
    training = pd.read_csv(OUT/"training.csv").set_index("fold_id")
    clocks = paths.groupby("fold_id").signal_ns.min()
    for fold, cut in clocks.items():
        record = training.loc[fold]
        assert cut == record.cutoff_ns
        eligible = frame.fold_id.lt(fold) & ((found & frame.retest_ns.lt(cut)) |
                                              (miss & frame.exit_base.lt(cut)))
        train = issued.loc[eligible]
        assert len(train) == record.train
        assert train.returned.sum() == record.train_returns
        assert (int(train.mature_ns.max()) if len(train) else -1) == record.max_train_maturity_ns < cut
        idx = frame.index[frame.fold_id.eq(fold)]
        assert len(idx) == record.test
        ps = issued.loc[idx, ["prior", "logistic", "hgb"]]
        if len(train) < 50:
            assert ps.isna().all().all()
        else:
            assert ps.notna().all().all()
            np.testing.assert_allclose(ps.prior, train.returned.mean())
    for row in metrics.itertuples():
        scope = issued if row.block == "all" else issued[issued.fold_id.between(int(row.block)*11, int(row.block)*11+10)]
        sample = scope.dropna(subset=["returned", "prior", "logistic", "hgb"])
        y, p = sample.returned.astype(int), sample[row.model]
        positive = y.sum()
        negative = len(y) - positive
        auc = (p.rank()[y.eq(1)].sum() - positive*(positive+1)/2) / (positive*negative)
        assert len(sample) == row.scored and positive == row.returns
        np.testing.assert_allclose([auc, ((p-y)**2).mean(), p.mean(), y.mean()],
                                   [row.auc, row.brier, row.mean_probability, row.base_rate])

    # Use the final eligible mask and test IDs from the independent week audit above.
    x = frame.loc[eligible, receipt["features"]]
    xt = frame.loc[idx, receipt["features"]]
    y = found[eligible].astype(int)
    assert len(idx) > 0 and len(y) >= 50
    with threadpool_limits(limits=1):
        imp = SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True).fit(x)
        scaler = RobustScaler().fit(imp.transform(x))
        z = np.clip(scaler.transform(imp.transform(x)), -8, 8)
        zt = np.clip(scaler.transform(imp.transform(xt)), -8, 8)
        logistic = LogisticRegression(C=1, max_iter=500).fit(z, y)
        hgb = HistGradientBoostingClassifier(**receipt["hgb"]).fit(x, y)
        np.testing.assert_allclose(logistic.predict_proba(zt)[:, 1], issued.loc[idx, "logistic"])
        np.testing.assert_allclose(hgb.predict_proba(xt)[:, 1], issued.loc[idx, "hgb"])
    verification = dict(pullbacks_checked=len(frame), weekly_cuts_checked=len(clocks),
                        metric_rows_checked=len(metrics), refit_fold=int(fold), refit_cases=len(idx),
                        retests_with_unknown_hold=int((found & frame.exit_base.lt(0)).sum()))
    (OUT/"verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
