import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.spot_trend_risk import AMBIGUOUS,CENTER,ESCAPE,GAP,NEITHER,extract,path
from experiments.amplitude_trailing_v1.spot_trend_fit import one_veto,prepare_blocks


def candle(o,h,l,c):
    return [o,h,l,c,10.]


def resolve(b):
    return path(np.array(b,float),0,1,100.,1.,.5,1.,len(b))


def test_persistent_outside_close_then_continuation_and_mirrored_short():
    b=[candle(100,100.2,99.3,99.4),candle(99.4,100.2,98.7,99)]
    assert resolve(b)[:3]==(ESCAPE,1,2)
    mirror=np.asarray(b,float);mirror[:,:4]=200-mirror[:,:4];mirror[:,[1,2]]=mirror[:,[2,1]]
    assert path(mirror,0,-1,100.,1.,.5,1.,len(b))[:3]==(ESCAPE,1,2)


def test_gap_open_precedes_competing_intrabar_extrema_and_unclear_when_open_inside():
    a=candle(100.,100.2,99.3,99.4)
    assert resolve([a,candle(100,101.2,98.9,99.8)])[:3]==(AMBIGUOUS,1,2)
    assert resolve([a,candle(98.9,101.2,98.7,100.)])[:3]==(ESCAPE,1,1)
    assert resolve([a,candle(101.1,101.2,98.7,100.)])[:3]==(CENTER,1,1)


def test_one_shock_recovery_gap_and_full_observed_neither():
    high_wick=candle(100,100.2,98.4,100.05)
    assert resolve([high_wick,candle(100,100.2,99.8,100.)])==(NEITHER,2,2,1)
    assert resolve([candle(100,100.2,99.3,99.4),candle(100,100.1,99.7,100.),high_wick])[0]==NEITHER
    assert resolve([candle(100,101.2,98.4,99.3),[np.nan]*5])[0]==CENTER
    assert resolve([[np.nan]*5,candle(98.8,99.2,98.1,98.5)])[0]==GAP


def test_features_only_use_through_signal_close_and_standing_bounds_are_static():
    prices=np.tile([99.,101.],40);b=np.column_stack([prices,prices+.1,prices-.1,prices,np.ones(80)*8])
    b[50]=candle(100.,100.2,98.8,99.)
    changed=b.copy();changed[51:,:4]=np.nan
    args=(np.array([50]),np.array([1]),np.array([24]),np.array([False]),np.array([1]))
    x,y,ok=extract(b,*args);u,z,admit=extract(changed,*args)
    assert np.allclose(x,u,equal_nan=True) and np.array_equal(ok,admit)
    assert ok[0] and z[0,0,0]==GAP and y[0,0,0]!=GAP


def test_equal_veto_quota_is_decided_online():
    d=pd.DataFrame(dict(month=[1]*12,phase=[0]*12,side=[1]*12,period=[2]*12,band=[1]*12))
    g,pos,full,_=prepare_blocks(d)
    s=np.array([.8,.1,.9,.4,.7,.2,.2,.2,.3,.2,.9,.1])
    a=one_veto(s,np.full(12,.7),g,pos);alt=s.copy();alt[3:]=1.
    b=one_veto(alt,np.full(12,.7),g,pos)
    assert np.array_equal(a[:3],b[:3]) and np.flatnonzero(a).tolist()==[0,9,10]
    assert full.sum()==10 and sum(a&full)==2


def test_direct_loss_target_uses_inclusive_dollar_floor_and_trade_risk():
    from experiments.amplitude_trailing_v1.spot_trend_direct import target

    d=pd.DataFrame({"net":[-.99,-1.,-1.49,-1.50,1.50],"risk":[.4,.4,1.,1.,1.]})
    assert target(d).tolist()==[0,1,0,1,0]


def test_independent_path_matches_competing_gaps_and_order_for_both_sides():
    from experiments.amplitude_trailing_v1.spot_trend_verify import independent_path

    rng=np.random.default_rng(11491)
    for side in (-1,1):
        for i in range(120):
            ticks=100.+np.cumsum(rng.normal(0,.32,(9,6)).ravel()).reshape(9,6)
            bars=np.c_[ticks[:,0],ticks.max(1),ticks.min(1),ticks[:,-1]]
            if i%7==0:bars[i%9]=np.nan
            assert path(bars,0,side,100.,.5,.35,.7,9)[:3]==independent_path(bars,side,100.,.5,.35,.7)


def test_predeclared_budget_equality_and_prefix_invariance_on_common_thirties():
    from experiments.amplitude_trailing_v1.spot_trend_budget import block_coordinates,veto

    d=pd.DataFrame(dict(month=[1]*32+[2]*32,phase=[0]*64,side=[1]*64,period=[1]*64,band=[0]*64))
    p=np.random.default_rng(44).uniform(size=64);changed=p.copy();changed[16:]=1
    for k in (3,5,10):
        group,pos,full=block_coordinates(d,k);q=np.full(len(d),1.-1/k)
        original=veto(p,q,group,pos,k)
        assert np.array_equal(original[:16],veto(changed,q,group,pos,k)[:16])
        assert np.all(np.bincount(group,weights=original)[np.unique(group[full])]==1)
        assert original[:30].sum()==30//k and original[32:62].sum()==30//k


def test_all_year_receipt_must_precede_secondary_outcome_loader(tmp_path):
    import json
    import pytest
    from experiments.amplitude_trailing_v1.build import sha256
    from experiments.amplitude_trailing_v1.spot_tail_secondary_freeze import PROTOCOL
    from experiments.amplitude_trailing_v1.spot_tail_secondary_score import verified_choices

    protocol=sha256(PROTOCOL);freeze=tmp_path/'frozen';choices=tmp_path/'decisions';freeze.mkdir();choices.mkdir()
    saved=freeze/'freeze.json';saved.write_text(json.dumps({'protocol':protocol}))
    partial={'freeze':sha256(saved),'protocol':protocol,'years':[{'year':2023},{'year':2024}]}
    (choices/'all_years_sealed.json').write_text(json.dumps(partial))
    with pytest.raises(ValueError,match='complete 2023'):
        verified_choices(freeze,choices)
