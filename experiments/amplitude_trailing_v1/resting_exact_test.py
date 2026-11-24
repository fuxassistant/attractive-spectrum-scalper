from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from experiments.amplitude_oracle_v1.run import sha256
from experiments.amplitude_trailing_v1 import resting_range as resting


def test_archive_is_byte_identical_to_original_training_source():
    path=Path(resting.legacy.__file__)
    assert sha256(path)=="35ed018064ab8cee3355b5a7dd28438e82c6b177c1f9c7220be3e1c81df4c5a0"


def test_decimal_ties_and_nearest_wall_ignore_binary_spelling():
    a=resting.exact_geometry(3915.1499999999996,3918.1,3916.4,1,0.)
    b=resting.exact_geometry(3915.15,3918.1,3916.4,1,0.)
    assert a==b and a["entry_limit"]==3915.2
    assert resting.exact_geometry(101.05,102.15,101.6,1,.15)["near"]
    assert not resting.exact_geometry(101.05,102.15,101.6,-1,.15)["near"]


def test_standing_fill_ends_risk_at_actual_cash_execution():
    day=SimpleNamespace(t_ns=np.array([0,1,2],np.int64),bid=np.array([100.,102.,98.]),
                        ask=np.array([100.2,102.2,98.2]))
    v1=resting.mark_outcome(day,1,0,100.,2,103.,True)
    v2=resting.mark_outcome(day,1,0,100.,2,103.,False)
    assert v1==pytest.approx((2.7,2.,4.)) and v2==pytest.approx((2.7,0.,0.))
    assert resting.mark_outcome(day,1,0,100.,2,98.,True)==pytest.approx((-.3-2,2.,4.))


def test_cancel_market_two_transits_and_no_extension_past_deadline():
    n=resting.NS
    t=np.arange(542,dtype=np.int64)*n
    bid=np.full(len(t),101.);bid[2:]=98.8
    day=SimpleNamespace(t_ns=t,bid=bid,ask=bid+.2)
    meta=resting.arrange(day,np.array([len(t)]),{"side":1,"stop_level":99.,"target_level":110.},n)
    assert meta["place"]==n+100_000_001 and meta["cancel"]==2*n+100_000_000
    assert meta["exit_ns"]==2*n+200_000_000
    day.bid[:]=101.
    meta=resting.arrange(day,np.array([len(t)]),{"side":1,"stop_level":99.,"target_level":110.},n)
    assert meta["cancel"]==541*n-100_000_000 and meta["exit_ns"]==541*n
    short=SimpleNamespace(t_ns=t[:2],bid=day.bid[:2],ask=day.ask[:2])
    meta=resting.arrange(short,np.array([2]),{"side":1,"stop_level":99.,"target_level":110.},n)
    assert not meta["send"] and meta["proof"]=="unknown"
