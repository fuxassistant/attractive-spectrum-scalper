import numpy as np
import pandas as pd

from .model import STUDIES, observed, geometry, trends, block_ci, fit_predict


def test_unknown_and_competitors_are_not_silently_failed():
    frame = pd.DataFrame({"return_status":["RETURN","NO_RETURN","GAP","JUMP","NA"],"depart_ns":[8,8,8,8,-1]})
    labels = observed(frame, STUDIES["revisit"])
    assert labels.iloc[:2].tolist() == [1.,0.]
    assert labels.iloc[2:].isna().all()


def test_frozen_predictions_ignore_future_and_calibration_targets():
    x = pd.DataFrame({"a":np.tile([-1.,0.,1.,np.nan],30),"tag":np.tile(["a","b"],60)})
    y = pd.Series(np.tile([0,1,1,0],30))
    mask = np.arange(len(x)) < 80
    replaced = y.copy()
    replaced[~mask] = 1-y[~mask]
    np.testing.assert_allclose(fit_predict(x,y,mask),fit_predict(x,replaced,mask))


def test_aligned_trend_changes_sign_at_retest():
    x = pd.DataFrame({"side":[1,-1], "depart_side":[1,-1], "return_sma20_gap_usd":[2.,2.],
                      "return_sma20_slope5_usd":[.5,.5]})
    got = trends(x,STUDIES["loss"],"sma20")
    assert got.iloc[0,0] == -got.iloc[1,0] < 0


def test_paired_week_interval_respects_exact_equality():
    days = pd.Series(pd.date_range("2026-06-01",periods=22,freq="B"))
    assert block_ci(days,np.zeros(len(days))) == (0.,0.)


def test_origin_geometry_ignores_the_realized_excursion():
    row = dict(kind="high",source="NYSE",phase="Europe",side=1,distance=2.,
        origin_ns=500_000_000_000,published_ns=100_000_000_000,deadline_ns=900_000_000_000,
        prior_days=2,prior_births=3,prior_60m_visits=1,prior_60m_dwell_s=10.,
        approach_1m=-1.,approach_5m=2.,origin_move1_usd=.2,origin_move5_usd=.5,
        origin_range5_usd=2.,origin_eff5=.25,return_max_excursion=7.)
    x = pd.DataFrame([row,dict(row,return_max_excursion=901.)])
    result = geometry(x, STUDIES["arrive"])
    pd.testing.assert_series_equal(result.iloc[0],result.iloc[1],check_names=False)
