import numpy as np
import pandas as pd
import pytest
from experiments.sixhour_exit.gru_management import LAT,protect
from experiments.sixhour_exit.gru_horizon import excursion,calibration
from experiments.sixhour_exit.gru_stop_state import first_risk,spaced
from experiments.sixhour_exit.gru_stop_day import make as day_context
from experiments.sixhour_exit.gru_stop_wait import retest
from experiments.sixhour_exit.gru_stop_mosaic import visits
from experiments.sixhour_exit.gru_initial import early
from experiments.sixhour_exit.gru_initial_target import routes
from experiments.sixhour_exit.gru_initial_exposure import excursion as exposure


def sample(last_segment=0,mirror=False):
    t=np.arange(6,dtype='int64')*LAT+LAT
    bid=np.array([999,1020,1034,1023,1002,1010],dtype='int32');ask=bid+1
    if mirror:bid,ask=2000-ask,2000-bid
    seg=np.array([0,0,0,0,last_segment,last_segment],dtype='int32');return t,t,bid,ask,seg


@pytest.mark.parametrize('side',[1,-1])
def test_stop_waits_for_costly_next_quote_and_keeps_earlier_order(side):
    data=sample(mirror=side==-1);t=data[0]
    cash,fill,trigger,active,reason,*_=protect(data,t[0],t[3]+LAT//2,t[4]+LAT//2,side,100.,2.,1.)
    assert (fill,trigger,active,reason)==(t[4],t[3],t[1],1)
    assert cash==pytest.approx(.2)


def test_parent_owns_exactly_simultaneous_send():
    data=sample();t=data[0];cash,end,send,active,reason,*_=protect(data,t[0],t[3],t[4],1,100.,2.,1.)
    assert (end,send,active,reason)==(t[4],t[3],t[1],0) and cash==pytest.approx(.2)


def test_gap_in_latency_has_no_invented_execution():
    data=sample(last_segment=1);t=data[0];cash,end,send,active,reason,*_=protect(data,t[0],t[5],-1,1,100.,2.,1.)
    assert np.isnan(cash) and (end,send,active,reason)==(t[4],t[3],t[1],-1)
    assert np.isnan(excursion(data,t[0],t[-1],1,100.)).all()


def test_unchanged_shadow_requires_only_executable_endpoints():
    data=sample(last_segment=1);t=data[0];cash,end,send,_,reason,*_=protect(data,t[0],t[4],t[5],1,100.,np.nan,1.)
    assert cash==pytest.approx(1.) and reason==0 and end==t[5]
    high,draw=excursion(sample(),t[0],t[-1],1,100.);assert high==pytest.approx(3.4) and draw==pytest.approx(3.2)


def test_walk_forward_level_width_ignore_future_trades():
    dates=pd.bdate_range('2026-01-01',periods=85);calendar=dates.strftime('%Y-%m-%d').tolist()
    rows=[dict(day=str(t.date()),entry=t.value+1,mature=t.value+2,phase=2,profit=2.,norm_high=2.+i/55,norm_draw=.3+i/55)
          for i,t in enumerate(dates)];f=pd.DataFrame(rows);cut=dates[63]
    src=calibration(f,calendar);other=f.copy();other.loc[other.mature.gt(cut.value),['profit','norm_high','norm_draw']]=1000.;changed=calibration(other,calendar)
    review=lambda x:x[x.cutoff.le(cut.value)].sort_values(['day','cadence','arm','phase']).reset_index(drop=True)
    pd.testing.assert_frame_equal(review(src),review(changed));assert (src.latest<src.cutoff).all()


def test_retests_require_real_distance_and_elapsed_time():
    tt=np.array([0,1,2,4,9,11,12,13],dtype='int64')*10**9
    mid=np.array([99.,100.,99.49,100.,98.,100.,98.,100.]);assert spaced(tt,mid,100.,2.)==1


def test_risk_label_competes_with_recovery_and_marks_unknown():
    d=sample();t=d[0];assert first_risk(d,t[1],t[-1],1,1.)==1
    assert first_risk(d,t[2],t[-1],1,1.)==-1
    assert first_risk(d,t[2],t[3],1,2.)==0
    gap=sample(last_segment=1);assert first_risk(gap,t[2],t[-1],1,2.)==-2


def test_additional_price_retest_keeps_parent_or_executes_after_crossing():
    data=sample();t=data[0]
    cash,end,why=retest(data,t[1],t[4],t[5],1.,1,100.,1.,.5);assert (cash,end,why)==(1.,t[5],1)
    cash,end,why=retest(data,t[2],t[5],-1,np.nan,1,100.,1.,.5);assert cash==pytest.approx(.2) and (end,why)==(t[4],2)


def test_intraday_context_is_empty_until_both_actions_mature():
    day='2026-07-01';state=pd.DataFrame(dict(entry=[1,2,3,4],day=[day]*4,now=[2,10,20,30],mature=[20,18,22,40],
             phase=[1,1,1,2],close=[3.,3.,1.,1.],hold=[0.,4.,1.,1.],scale=[1.]*4));p=state[['entry']].assign(ev=0.)
    result=day_context(state,p,[day]).set_index('entry');assert result.today_n.tolist()==[0,0,1,3]
    assert result.today_only.tolist()==[False,False,False,True];assert result.phase_only.tolist()==[False]*4


def test_poi_visit_confirmation_waits_for_publication_and_five_snapshots():
    ns=10**9;clock=np.arange(13,dtype='int64')*ns;mid=np.r_[np.full(8,100.),np.full(5,101.5)]
    pubs=np.full(4,np.iinfo(np.int64).max,np.int64);pubs[0]=3*ns;pubs[3]=2*ns
    when,level=visits(clock,mid,pubs,200,1.);assert when.tolist()==[7*ns,12*ns] and level.tolist()==[200,203]


def test_poi_visits_cannot_count_across_missing_seconds():
    ns=10**9;clock=np.array([0,1,2,4,5,6],dtype='int64')*ns;pub=np.array([0],dtype='int64')
    stamps,levels=visits(clock,np.full(6,100.),pub,200,1.);assert not len(stamps) and not len(levels)


@pytest.mark.parametrize('side',[1,-1])
def test_initial_barrier_uses_first_native_confirmation_and_latency(side):
    t=np.array([0,1,3,5,7,7.05,7.15,8])*10**9;t=t.astype('int64')
    bid=np.array([999,985,985,985,984,984,970,1002]);ask=bid+1
    if side<0:bid,ask=2000-ask,2000-bid
    data=t,t,bid,ask,np.zeros(len(t),dtype='int32')
    cash,end,reason,send=early(data,t[0],100.,side,5.,1.,5*10**9,t[-1],t[-1],.2)
    assert reason==2 and send==t[4] and end==send+LAT and cash==pytest.approx(-1.6)
    # A real recovery at t=5 resets the adverse timer.
    if side>0:bid[3]=995
    else:ask[3]=1005
    cash,end,reason,send=early(data,t[0],100.,side,5.,1.,5*10**9,t[-1],t[-1],.2)
    assert reason==0 and cash==pytest.approx(.2)


def test_initial_barrier_turns_off_on_first_favorable_cross_and_respects_parent_send():
    data=sample();t=data[0]
    cash,end,reason,send=early(data,t[0],100.,1,1.,4.,0,t[-1],t[-1],1.)
    assert (reason,send,end)==(1,t[1],t[-1]) and cash==1.
    cash,end,reason,send=early(data,t[0],100.,1,1.,.1,0,t[0],t[1],2.)
    assert (reason,send,end)==(0,t[0],t[1]) and cash==2.


@pytest.mark.parametrize('side',[1,-1])
def test_entry_routes_price_each_side_and_portfolio_drawdown(side):
    data=sample(mirror=side<0);t=data[0]
    stamp=routes(data,t[0],t[-1],1.,side)
    # The prospective parent mark reaches two. Inverse entry pays a separate spread.
    assert stamp.tolist()==[[t[1],-1],[-1,-1]]
    cash,low,high,dd,under=exposure(data,t[0],t[-1],100.,side)
    assert [cash,low,high,dd,under]==pytest.approx([1.,-.1,3.4,3.2,.1])
    bad=sample(last_segment=1,mirror=side<0)
    assert routes(bad,t[0],t[-1],1.,side).tolist()==[[t[1],-2],[-2,-2]]
    assert np.isnan(exposure(bad,t[0],t[-1],100.,side)).all()
