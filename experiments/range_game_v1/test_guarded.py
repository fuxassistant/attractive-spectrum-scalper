"""A close can veto an order. The opening fill cannot veto itself."""
import numpy as np
from experiments.range_game_v1.guarded import guard,TOUCH_INDEX
from experiments.range_game_v1.manager import replay
from experiments.range_game_v1.state import FEATURES


def test_same_geometry_long_and_short_and_fill_gap():
    side=np.zeros(120,dtype=int)
    side[:4]=[1,-1,1,-1]
    s=dict(touch=side,signal_close=np.full(120,105.),lower=np.full(120,100.),upper=np.full(120,110.),
           valid=np.ones(120,bool),opens=np.full(121,105.),x=np.zeros((120,len(FEATURES))))
    s["signal_close"][:4]=[98.9,111.,99.2,110.8]
    s["opens"][:4]=[104.,104.,98.,112.]
    guard(s)
    np.testing.assert_array_equal(s["touch"][:4],[0,0,1,-1])
    np.testing.assert_array_equal(s["x"][:,TOUCH_INDEX],s["touch"])
    for t in [2,3]:
        trade=replay(s,t,mode="hard")["trades"][0]
        assert trade["side"]*(trade["entry_price"]-trade["stop"])<0
        assert trade["side"]*(s["signal_close"][t]-trade["stop"])>0
