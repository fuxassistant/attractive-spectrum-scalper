import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.quote_null_data import (
    HERE, NS, native_params, organize, projected_day, quote_ticks, transform,
)
from experiments.amplitude_trailing_v1.quote_null_learn import apply, fit, utility
from experiments.amplitude_trailing_v1.quote_null_report import finite_means, resampled_days
from experiments.amplitude_trailing_v1.quote_null_synthetic import START, END, STRIDE, synthetic_day

CFG=json.loads((HERE/"quote_null_protocol.json").read_text())


def test_exact_half_tick_projection_reflects_only_the_event_clock_block():
    t=np.array([0,1,2,2,3,4,5,6,7],dtype=np.int64)*NS
    bid=np.array([10,11,13,14,15,0,50,51,53],dtype=np.int64)
    ask=np.array([12,12,15,15,17,0,51,53,56],dtype=np.int64)
    seg=np.array([0,0,0,0,0,-1,1,1,1],dtype=np.int32)
    signs=np.array([1,-1,1,-1],dtype=np.int8)
    b,a=transform(t,bid,ask,seg,2*NS,signs)
    assert np.array_equal(a-b,ask-bid)
    assert b[6]==bid[6] and a[6]==ask[6]
    sums=bid+ask
    changed=(b+a)[1:]-(b+a)[:-1]
    valid=(seg[1:]==seg[:-1])&(seg[1:]>=0)
    np.testing.assert_array_equal(changed[valid],np.diff(sums)[valid]*signs[(t[1:]//(2*NS))[valid]])
    b,a=transform(t,bid,ask,seg,2*NS,np.ones(4,dtype=np.int8))
    np.testing.assert_array_equal(b,bid)
    np.testing.assert_array_equal(a,ask)


def test_transform_reproducible_future_prefix_and_organizer_recomputes_levels():
    day,_=synthetic_day("2025-10-01",False)
    bt,at=quote_ticks(day)
    new,sha=projected_day(day,bt,at,15,7)
    new2,sha2=projected_day(day,bt,at,15,7)
    assert sha==sha2
    np.testing.assert_array_equal(new.bid,new2.bid)
    assert np.max(np.abs(new.bid-day.bid))>2.
    bids=bt.copy()
    asks=at.copy()
    cut=9*3600
    bids[cut:]+=50
    asks[cut:]+=50
    changed,_=projected_day(day,bids,asks,15,7)
    np.testing.assert_array_equal(new.bid[:cut],changed.bid[:cut])
    origins,_=organize(day,"real",CFG,START,START,STRIDE)
    modified,_=organize(new,"null",CFG,START,START,STRIDE)
    assert float(origins.lower.iloc[0])!=float(modified.lower.iloc[0])
    assert origins.decision_ns.iloc[0]==modified.decision_ns.iloc[0]


def test_roles_and_training_fallback_depend_only_on_prefix_cell():
    x=pd.DataFrame(dict(eligible=[True,True,True,False],iterations=[0,0,2,0],
                        width=[1.,1.,1.,np.nan],position_frac=[.1,.8,.4,np.nan]))
    y=np.array([[0,1.,-1.],[0,2.,-1.],[0,2.,-1.],[0,0.,0.]])
    m=fit(x,y,"shape32")
    assert apply(x,"shape32",m).tolist()==[1,1,1,0]
    all_y=utility(np.full((3,20),np.nan),"exit")
    assert (all_y[:,0]==0).all() and np.isnan(all_y[:,1:]).all()
    long=SimpleNamespace(position_frac=.3,lower=100.,upper=108.,width=8.)
    short=SimpleNamespace(position_frac=.7,lower=92.,upper=100.,width=8.)
    p,q=native_params(long,CFG),native_params(short,CFG)
    np.testing.assert_array_equal(p[:,0],-q[:,0])
    np.testing.assert_allclose(p[:,1]+q[:,1],200.)


def test_bootstrap_preserves_contiguous_trading_dates_and_unknown_values():
    blocks=resampled_days(41,35,5)
    assert blocks.shape==(35,41)
    for k in range(0,40,5):
        assert np.all(np.diff(blocks[:,k:k+5],axis=1)==1)
    means,counts=finite_means(np.array([1.,np.nan,.5,-.5]),np.array([0,0,1,1]))
    assert np.array_equal(counts,[1,2])
    np.testing.assert_allclose(means,[1.,0.])


def test_placed_effect_has_both_signs_before_evaluation_and_paths_are_bounded():
    day,labels=synthetic_day("2025-10-01",False)
    assert np.abs(np.diff(day.bid)).max()<.201
    _,y=organize(day,"planted",CFG,START,END,STRIDE)
    y=y[(y.latency==100)&(y.target_fraction==1.5)&y["mode"].eq("reclaim")]
    future=np.array([labels[int(t)][1] for t in y.origin_ns],dtype=bool)
    change=y.net_balanced-y.net_hard
    assert change[future].mean()>1 and change[~future].mean()<-1
    # No feature is allowed to use this synthetic truth flag.
    assert "synthetic_reversal" not in apply.__code__.co_names
