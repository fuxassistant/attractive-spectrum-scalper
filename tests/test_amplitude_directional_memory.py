import numpy as np

from experiments.amplitude_trailing_v1.corridor_state import features
from experiments.amplitude_trailing_v1.corridor_verify import choose_oco, reference_shape
from experiments.amplitude_trailing_v1.dynamic_verify import tail
from experiments.amplitude_trailing_v1.side_memory import (
    ACT,CODE,DD,ENTRY,EXIT,FAVOR,LVETO,MAE,NET,NL,NS,NSHORT,PNL,RISK,STATUS,STRICT,WHY, Policy,replay)


def tape():
    t=np.arange(10,dtype=np.int64)*720*NS
    a=np.zeros((len(t),2,10));a[:,:,STATUS]=1;a[:,:,RISK]=1.;a[:,:,MAE]=.1;a[:,:,DD]=.1
    a[:,0,ENTRY]=10*NS;a[:,1,ENTRY]=20*NS;a[:,:,EXIT]=40*NS
    a[:,0,NET]=-1.;a[:,1,NET]=2.;a[:,0,WHY]=4;a[:,1,WHY]=3
    a[:,1,STRICT]=1;a[:,1,FAVOR]=1
    return t,np.zeros(len(t),dtype=np.int64),np.ones(len(t),dtype=bool),a


def test_directional_veto_preserves_other_side_and_uses_self_exits_only():
    t,seg,allow,a=tape();p=Policy('test')
    result=replay(t,seg,allow,a,p)
    assert result[:3,ACT].tolist()==[3,3,3] and result[:3,NSHORT].tolist()==[0,0,0]
    assert result[3,ACT]==2 and result[3,LVETO] and result[3,PNL]==2.
    assert result[3,NL]==3 and result[4,NSHORT]==1
    pooled=replay(t,seg,allow,a,Policy('pooled',mode=2))
    assert pooled[3,ACT]==0
    observed=replay(t,seg,allow,a,Policy('observed',shadow=True))
    assert observed[3,NSHORT]==3 and observed[3,ACT]==2


def test_maturity_boundary_reset_uncensored_and_future_poison():
    t,seg,allow,a=tape();p=Policy('one',1,1)
    a[0,0,EXIT]=720*NS  # deliberately force an exact-time boundary outside corpus convention
    r=replay(t,seg,allow,a,p)
    assert r[1,ACT]==3 and r[1,NL]==0
    seg[3:]=1
    a[3,0,STATUS]=2;a[3,0,EXIT]=-1;a[3,0,NET]=np.nan
    r=replay(t,seg,allow,a,p)
    assert r[3,NL]==0 and r[3,CODE]==2 and r[4,NL]==0
    changed=a.copy();changed[6:,:,NET]=1e8;changed[6:,:,ENTRY]=55*NS
    k=replay(t,seg,allow,changed,p)
    np.testing.assert_array_equal(r[:6],k[:6])
    assert r[6,ACT]==k[6,ACT]


def test_oco_tie_censor_before_or_after_visible_trigger():
    a=dict(status='UNKNOWN',entry_offset_ns=469,side=1)
    b=dict(status='COMPLETE',entry_offset_ns=469,side=-1,net=999.)
    assert choose_oco(a,b)['reason']=='TIE'
    assert choose_oco(a,{**b,'entry_offset_ns':470})==a
    assert choose_oco({'status':'UNKNOWN'},b)==b
    assert choose_oco({'status':'UNKNOWN'},{'status':'NO_ENTRY'})=={'status':'UNKNOWN'}


def test_flat_width_threshold_and_independent_tilted_mirror():
    t=np.arange(361);wave=np.sin(t*.19)*1.8+.013*t
    for tilt in [False,True]:
        hi,lo,x=features(wave,.1,tilt)
        edge,xx=reference_shape(wave,.1,tilt)
        np.testing.assert_allclose([hi,lo],edge,atol=1e-10)
        np.testing.assert_allclose(x,xx,atol=1e-9)
        mirrored,xx2=reference_shape(100-wave,.1,tilt)
        np.testing.assert_allclose(mirrored,100-edge[::-1],atol=1e-9)
        assert abs(x[0]-xx2[0])<1e-8 and abs(x[1]+xx2[1])<1e-8 and abs(x[2]+xx2[2]-1)<1e-8
        assert x[3]==xx2[4] and x[4]==xx2[3]
    constant=np.zeros(361)
    assert np.isnan(features(constant,.1,False)[2]).all()
    # Fractional tail is computed from the actual order statistic, including a fraction of the second-worst day.
    q,es=tail(np.arange(15))
    assert q==1.4 or np.isclose(q,1.4)
    assert np.isclose(es,1/3)
