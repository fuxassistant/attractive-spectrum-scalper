import numpy as np
import pandas as pd
import pytest

from .contact import continue_open, next_zone
from .risk_review import risk_exposure
from experiments.landmark_level_routes.paths import NS


@pytest.mark.parametrize("side", [-1, 1])
def test_next_zone_requires_published_separate_band_and_enough_clearance(side):
    # Bin centers are half-dollar ticks. At contact the first near lip is 100.
    lips = np.array([100., 100.5, 101., 101.5, 102., 103.])
    centers = 100. + side * (lips - 100. + .5)
    zones = pd.DataFrame(dict(bank=["clock"]*6, published=[0,0,0,11,2,0], bin=centers*2))
    assert next_zone(zones,side,10,100.+side*.5,100.,1.) == (100.+side*2, 2)


@pytest.mark.parametrize("side", [-1, 1])
def test_existing_position_has_single_liquidation_and_no_second_entry(side):
    times = (np.array([0,.25,.5,.6,1,1.1]) * NS).astype("int64")
    liquid = 1000 + side * np.array([0,5,20,16,11,9])
    bid = liquid if side == 1 else liquid-4
    ask = bid + 4
    trigger, exit_ns, price, why = continue_open(times,times,bid,ask,np.ones(6,dtype=int),
            0,side,100.+side*2,100.-side,NS)
    assert why == 2 and trigger == NS // 2 and exit_ns == 600_000_000
    assert price == pytest.approx(100. + side*1.6)


def test_risk_budget_is_frozen_to_training_and_only_reduces_position():
    x = pd.DataFrame(dict(side=[1,-1,1], decision_ask=[100.,100.,100.],
                decision_bid=[99.,99.,99.], edge=[98.,101.,89.], guard_distance=[1.,1.,1.],
                split=["train","train","test"]))
    risk, ref, ounces = risk_exposure(x)
    assert risk.tolist() == [3.,3.,12.]
    assert ref == 3. and ounces.tolist() == [1.,1.,.25]
