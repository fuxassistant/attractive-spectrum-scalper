import itertools

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.address_verify import NS, TICK, reconstruct
from experiments.amplitude_trailing_v1.profit_stability import score_columns, simultaneous_max


def test_address_groups_partial_closes_snapshot_age_and_price():
    dtype=[('flags','u1'),('action','S1'),('side','S1'),('size','i8'),('price','i8')]
    center=31_000*TICK
    # First two T records belong to one native group and receive the same publication time.
    raw=np.array([(0,b'T',b'B',2,center),(0,b'T',b'B',3,center+TICK),
        (0,b'A',b'B',7,center-TICK),(32,b'C',b'A',19,center),
        (0,b'M',b'B',15,center),(0,b'T',b'N',8,center),(0,b'F',b'A',12,center+2*TICK),
        (0,b'C',b'A',51,center)],dtype=dtype)
    final=np.array([2,3,5,7,8]); stamps=np.array([41,56,60,61,62])*NS
    got=reconstruct(final,stamps,np.arange(1,9),raw,61*NS,{'trigger':center})
    assert got['trigger_5s_buy_T']==0 and got['trigger_20s_buy_T']==0
    assert got['trigger_20s_bid_A']==7 and got['trigger_5s_bid_A']==0
    assert got['trigger_5s_ask_C']==0 and got['trigger_5s_M_count']==1
    assert got['trigger_5s_unknown_T']==8 and got['trigger_5s_ask_F']==0
    earlier=reconstruct(final,stamps,np.arange(1,9),raw,100*NS,{'trigger':center})
    assert earlier['trigger_prior_buy_T']==5 and earlier['trigger_prior_bid_A']==7
    assert earlier['trigger_prior_M_count']==1


def test_weekwise_max_preserves_same_sign_for_all_rows_within_week_and_all_arms():
    dates=pd.to_datetime(['2025-12-01','2025-12-02','2025-12-09','2025-12-17'])
    y=np.array([[.7,.7,.2],[-.2,-.2,-.3],[.8,.8,-.4],[-.1,-.1,1.1]])
    observed=max(0.,score_columns(y).max())
    maxima=[]
    for a,b,c in itertools.product([-1.,1.],repeat=3):
        signed=y*np.array([a,a,b,c])[:,None]
        maxima.append(max(0.,score_columns(signed).max()))
    result=simultaneous_max(y,dates,'week')
    assert result['exact'] and result['draws']==8 and result['independent_sign_groups']==3
    assert result['observed_max']==observed
    assert result['max_adjusted_tail']==np.mean(np.asarray(maxima)>=observed-1e-12)
