"""Independently reconstruct predictions, eligibility, cash and missing outcomes."""
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run import OUT, SRC


def verify():
    pred = pd.read_parquet(OUT/"predictions.parquet")
    source = pd.read_parquet(SRC/"evaluation/ledger.parquet").set_index("origin_id").loc[pred.origin_id]
    receipt = json.loads((OUT/"receipt.json").read_text())
    np.testing.assert_array_equal(source.signal_ns, pred.signal_ns)
    models = joblib.load(OUT/"models.joblib")
    sample = np.random.default_rng(81512).choice(len(pred),128,replace=False)
    with np.load(SRC/"data/arrays.npz") as bank:
        row = pd.Index(bank["origin_id"]).get_indexer(pred.origin_id.iloc[sample])
        x = bank["static"][row]
    for name,(model,calibrator) in models.items():
        if name.startswith("usd_"):
            fresh = calibrator.predict(model.predict(x).reshape(-1,1))
            np.testing.assert_allclose(fresh, pred["ev_"+name[4:]].iloc[sample],atol=1e-7)
        else:
            raw = model.predict_proba(x)[:,1]
            fresh = calibrator.predict_proba((np.log(raw)-np.log1p(-raw)).reshape(-1,1))[:,1]
            np.testing.assert_allclose(fresh, pred[name].iloc[sample],atol=1e-8)
    # Rebuild from the saved scores only, independent of the persisted action columns.
    inv = pred.follow_if_any.lt(.5)
    sign = np.where(inv,-1,1)
    choose = pred.chosen_win.ge(receipt["win_cut"])
    control = pred.chosen_loss4.le(receipt["risk_cut"])
    actions = dict(follow=np.ones(len(pred)),invert=-np.ones(len(pred)),wait=np.zeros(len(pred)),
                   direction=sign,confident=sign*choose,bounded=sign*choose*control,
                   positive_ev_exploratory=np.where(pred.ev_follow.ge(pred.ev_opp),1,-1)
                   *pred[["ev_follow","ev_opp"]].max(axis=1).gt(0))
    accounts = pd.read_csv(OUT/"accounts.csv").set_index(["policy","clock"])
    for name,action in actions.items():
        np.testing.assert_array_equal(action,pred[name+"_action"])
        for clock in ["fixed","released"]:
            take = pred[name+"_"+clock].to_numpy()
            if clock == "fixed":
                np.testing.assert_array_equal(take,pred.common & (action != 0))
            else:
                # Every admitted action was free. Every denied nonzero action was busy.
                close = np.where(source.exit_ns<0,source.signal_ns+901_000_000_000,source.exit_ns)
                prev_end = pd.Series(np.where(take,close,-1)).cummax().shift(1,fill_value=-1)
                np.testing.assert_array_equal(take,(source.signal_ns.to_numpy() >= prev_end) & (action!=0))
            pnl = np.where(np.asarray(action)[take] == 1,source.follow[take],source.opp[take])
            row = accounts.loc[name,clock]
            assert row.trades == len(pnl) and row.unknown == np.isnan(pnl).sum()
            np.testing.assert_allclose(np.nansum(pnl),row.known_usd,atol=1e-7)
    assert pred.origin_id.nunique() == len(pred) and np.array_equal(inv,np.ones(len(inv)))
    print(f"Verified {len(models)} saved models on {len(sample)} rows, {len(accounts)} ledgers and {len(pred)} unique proposals")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        verify()
