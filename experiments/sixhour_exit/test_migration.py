import numpy as np
import pytest
from experiments.sixhour_exit.migration import discover,initial,confirmation,child
from experiments.sixhour_exit.test_exit import tape
from experiments.sixhour_exit.paths import NS,LAT


def test_requires_published_dwell_and_two_subsequent_confirmations():
    prices=np.r_[101.,np.full(32,99.),99.2,100.4,100.3,99.,100.6,100.3,101.,103.,104.,105.]
    d=tape(prices);raw,t,b,a,seg=d;ids=np.arange(len(t));bins=np.floor((a+b)/10.+.5).astype('int64')
    birth,level,modal,near=discover(d,t,ids,bins,LAT,t[-1],1,104.,101.1,0.)
    assert (birth,level,modal,near)==(31*NS,99.,30,30)
    signal,side,release,flag=confirmation(d,t,ids,birth+LAT,t[-1],level,LAT,0.)
    assert signal==release==35*NS and side==1 and flag==1
    truncated=(raw[:32],t[:32],b[:32],a[:32],seg[:32])
    assert discover(truncated,t[:32],ids[:32],bins[:32],LAT,birth+1,1,104.,101.1,0.)==(birth,level,modal,near)


def test_empty_position_quits_on_gap_but_open_position_unknown():
    d=tape([100,101,101,102,103,104,105,106]);raw,t,b,a,seg=d;seg[3:]=1
    sig,side,_,flag=confirmation(d,t,np.arange(len(t)),NS,t[-1],100.,LAT,0.)
    assert (sig,side,flag)==(-1,0,-1)
    amount,end,reason=child(d,NS,1,99.,106.,6*NS,1.,LAT,0.,0)
    assert np.isnan(amount) and (end,reason)==(-1,-1)


@pytest.mark.parametrize('side',(1,-1))
def test_parent_exit_symmetric_and_stress_changes_both_fills(side):
    data=tape(100+side*np.array([0,1,2,3,4,5,6,7.]))
    old,end,reason,paid,*_=initial(data,0,side,100+side*3,6*NS,LAT,0.)
    wide,end2,reason2,*_=initial(data,0,side,100+side*3,6*NS,5*LAT,.25)
    assert (reason,reason2,end,end2)==(1,1,3*NS+LAT,3*NS+5*LAT)
    assert old==pytest.approx(2.8) and wide==pytest.approx(2.7)


def test_closing_before_confirmation_never_issues_a_second_order():
    d=tape([100,99,98,97,96,95,94,93])
    stamp,side,release,flag=confirmation(d,d[1],np.arange(8),2*NS,3*NS,98.,LAT,0.)
    assert stamp==-1 and side==0 and release==3*NS and flag==0
