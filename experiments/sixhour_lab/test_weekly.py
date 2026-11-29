import numpy as np
import pandas as pd
from .weekly import weeks, choose


def test_flat_weeks_count_and_unknown_trade_censors_whole_week():
    d=pd.DataFrame({"A":[1.,2.,0.,0.,5.,np.nan]},index=pd.to_datetime(
        ["2026-01-05","2026-01-06","2026-01-12","2026-01-13","2026-01-19","2026-01-20"]))
    w=weeks(d)
    np.testing.assert_allclose(w.A,[3.,0.,np.nan],equal_nan=True)


def test_selection_excludes_live_week_and_falls_back_to_wait():
    d=pd.DataFrame({"WAIT":[0.]*5,"risk":[1.,1.,1.,1.,-1000.]},
        index=pd.date_range("2026-01-05",periods=5,freq="7D"))
    assert choose(d,pd.Timestamp("2026-02-03"),4,"median")=="risk"
    assert choose(d,pd.Timestamp("2026-01-06"),4,"median")=="WAIT"
