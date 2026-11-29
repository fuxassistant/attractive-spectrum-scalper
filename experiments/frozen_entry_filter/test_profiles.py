import numpy as np
import pandas as pd
import pytest

from experiments.frozen_entry_filter.freeze import frozen_rule, encoded_rule
from experiments.frozen_entry_filter.profiles import concentration, hour_profile, timestamps


def test_exact_cells_and_strict_boundaries():
    frame=pd.DataFrame({"scale":[5,5,5,5,5,2,5,5],"x_spread":[.3,.31,1,1.01,.5,.5,np.nan,.5],
                        "prior_seconds":[901,901,901,901,900,901,901,np.nan]})
    assert frozen_rule(frame).tolist()==[False,True,True,False,False,False,False,False]


def test_published_spread_precision_is_distinct_from_three_physical_ticks():
    frame=pd.DataFrame(dict(scale=5,x_spread=np.array([.2,.3,.4,1.,1.1],dtype=np.float32),
                            x_spread_nano=[200000000,300000000,400000000,1000000000,1100000000],
                            prior_seconds=901))
    assert encoded_rule(frame).tolist()==[False,True,True,True,False]
    assert frozen_rule(frame).tolist()==[False,False,True,True,False]


def test_leave_two_winners_out_keeps_unknown_and_does_not_drop_losses():
    result=concentration([8,4,-7,0,np.nan])
    assert result["known_cash"]==5 and result["without_best_2"]==-7
    assert result["without_best_3"]==-7 and result["unknown"]==1
    assert result["gross_share_best_2"]==1
    assert concentration([-2,0])["without_best_2"]==-2
    assert concentration([np.nan])["gross_share_best_2"] is None


def test_trade_attribution_respects_dst_and_real_zero():
    index=pd.to_datetime(["2026-09-10T22:50Z","2026-11-02T22:00Z"],utc=True)
    frame=pd.DataFrame(dict(policy="filter",cash=[0,np.nan],date=["2026-09-11","2026-11-02"],
                            entry_ns=index.as_unit("ns").astype("int64")))
    data=timestamps(frame)
    assert data.hour_warsaw.tolist()==[0,23]
    h=hour_profile(data,["filter"]).set_index("hour_utc")
    assert h.at[22,"entries"]==2 and h.at[22,"unknown"]==1 and h.at[22,"known"]==1
    assert h.at[0,"entries"]==0 and h.at[22,"known_cash"]==pytest.approx(0)
