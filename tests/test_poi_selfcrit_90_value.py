import numpy as np
import pandas as pd

from experiments.poi_selfcrit_90.value import choose, release_prior, utility


def test_choose_preserves_hold_for_no_predicted_positive_increment():
    scores = np.array([[-.4, -.2], [.10, .11], [.22, .11], [.22, .22]])
    assert choose(scores, .12).tolist() == ["hold", "hold", "close", "close"]


def test_reverse_fallback_matches_close_when_native_l1_has_only_one_lot():
    data = pd.DataFrame({"close_inc": [3.], "reverse_inc": [3.], "hold_inc": [1.], "risk": [2.]})
    assert utility(data, ["reverse"]).tolist() == [1.]
    assert utility(data, ["hold"]).tolist() == [0.]


def test_release_priors_ignore_future_labels():
    n = 60
    d = pd.DataFrame({"split": ["train"] * 50 + ["cal"] * 10, "date": np.arange(n),
                      "release": np.resize(["FORWARD", "BACK", "OTHER"], n)})
    for col in ["lag_min","age_sec","x_dist_return","x_risk","x_spread","x_range300","x_move60"]:
        d[col] = np.arange(n) % 4
    before = release_prior(d)
    d.loc[d.date >= 40, "release"] = "BACK"
    after = release_prior(d)
    np.testing.assert_allclose(before.iloc[:50], after.iloc[:50], equal_nan=True)
