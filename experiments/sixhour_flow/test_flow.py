import numpy as np
import pandas as pd
from experiments.sixhour_flow.features import window
from experiments.sixhour_flow.models import forecasts
from experiments.sixhour_flow.event_execution import pay
from experiments.sixhour_flow.organizer import location
from experiments.sixhour_flow.evaluate import ledger
from experiments.sixhour_flow.poc import execute,physical
from experiments.sixhour_flow.micro_labels import one
from experiments.sixhour_flow.moving_lines import converge,flat_sma
from experiments.sixhour_flow.delayed import wait_for
from experiments.sixhour_flow.shape import loops,pivots
from experiments.sixhour_flow.legs import blocks,tokens
from experiments.sixhour_flow.risk_paths import scan


def test_effort_uses_only_available_quotes_and_trades():
    t = np.arange(8,dtype="int64") * 10**9
    mid = np.array([10.,11.,12.,11.,12.,13.,400.,10.])
    spread = np.full(8,.2)
    volume = np.arange(8,dtype=float)+1
    def read(stop):
        return window(t[:stop],mid[:stop],spread[:stop],np.ones(stop),t[:stop],
                      mid[:stop],volume[:stop],np.ones(stop),t[5],4,1,11.)
    a,b=read(8),read(6)
    np.testing.assert_allclose(list(a.values()),list(b.values()),equal_nan=True)
    assert a["volume"]==18 and a["net"]==2.


def test_quote_outage_is_missing():
    t=np.arange(12,dtype="int64")*10**9
    seg=np.r_[np.ones(5),np.full(7,2)]
    a=window(t,np.arange(12.),np.ones(12),seg,t,np.arange(12.),np.ones(12),
             np.ones(12),t[6],4,1,1.)
    assert np.isnan(a["net"]) and np.isnan(a["volume"])


def test_walkforward_withholds_current_day_and_week():
    f=pd.DataFrame({"date":["2026-03-30","2026-03-31","2026-04-01","2026-04-02","2026-04-06"],
                    "decision_ns":[1,3,5,7,9],"maturity":[2,4,6,8,10]})
    x=np.column_stack((np.ones(5),np.arange(5)))
    y=np.array([1.,2.,3.,4.,5.])
    normal=forecasts(x,f,y)
    y[2]=900
    changed=forecasts(x,f,y)
    np.testing.assert_allclose(normal[:3],changed[:3],equal_nan=True)
    assert normal[3,0]==changed[3,0] and normal[3,2]==changed[3,2]
    assert normal[3,1]!=changed[3,1] and normal[4,2]!=changed[4,2]


def test_latency_reprices_gap_and_trailing_floor_does_not_loosen():
    ns=10**9
    t=np.arange(8,dtype="int64")*ns
    b=np.array([100.,100.,103.,104.,101.,99.,98.,97.])
    a=b+.5
    seg=np.zeros(len(t),dtype="int32")
    cash,end,reason,*_=pay(t,t,b,a,seg,0,1,6*ns,1.,ns,True)
    assert cash==-1.5 and end==5*ns and reason==3
    fixed=pay(t,t,b,a,seg,0,1,6*ns,1.,ns,False)
    assert fixed[:3]==(3.5,3*ns,1)
    seg[4:]=1
    stopped=pay(t,t,b,a,seg,0,1,6*ns,1.,ns,True)
    assert np.isnan(stopped[0]) and stopped[2]==-1


def test_same_side_close_short_and_missing_episode_blocks_remaining_day():
    ns=10**9
    t=np.arange(5,dtype="int64")*ns
    b=np.array([102.,101.,100.,99.,98.])
    a=b+.4
    closed=pay(t,t,b,a,np.zeros(len(t),dtype="int32"),0,-1,3*ns,20.,0,False)
    assert np.isclose(closed[0],2.6) and closed[1:3]==(3*ns,0)
    f=pd.DataFrame({"date":["D1"]*3+["D2"],"uid":["a","b","c","d"],
                    "decision_ns":[1,3,5,7],"pay":[1.,np.nan,20.,2.],"end":[2,-1,6,8]})
    d,tr=ledger(f,np.ones(4),"pay","end",["D1","D2","D3"])
    assert tr.uid.tolist()==["a","b","d"] and d.unknown.tolist()==[True,False,False]
    assert np.isnan(d.net.iat[0]) and d.net.iat[2]==0


def test_poi_orientation_flips_and_membership_is_side_independent():
    points=np.array([2.,1.,1.25,2.,1.,0.])
    a=location(1.,1,1.25,points,points[-3:])
    b=location(1.,-1,1.25,points,points[-3:])
    assert a["offset"]==-b["offset"] and a["visits"]==2 and a["dwell"]==b["dwell"]


def test_literal_midpoint_band_is_distinct_from_a_jump_and_executable_side():
    ns=10**9
    t=np.arange(6,dtype="int64")*ns
    b=np.array([999,999,1039,1039,1021,1021],dtype="int32")
    a=b+2
    seg=np.zeros(len(t),dtype="int32")
    y=physical(t,t,b,a,seg,0,3*ns,100.,2.,1)
    assert y[:5]==(0.,0.,1.,0.,1.)
    y2=physical(t,t,b,a,seg,0,5*ns,100.,2.,1)
    assert y2[0]==1.
    trade=execute(t,t,b,a,seg,0,1,3*ns,100.,1.5,1.,False,ns//10)
    assert np.isclose(trade[0],3.8) and trade[1:]==(2*ns+ns//10,1)


def test_marked_micro_return_uses_two_sides_and_keeps_uncovered_unknown():
    ns=10**9
    t=np.arange(10,dtype="int64")*ns
    b=np.full(10,999,dtype="int32")
    a=b+2
    values,pace=one(t,t,b,a,np.ones(10,dtype="int32"),0,1,3*ns,1.)
    assert pace==3. and values[0,0]==0. and np.isclose(values[0,6],-.2)
    assert np.isclose(values[0,7],-.2) and np.isnan(values[-1]).all()


def test_mean_can_meet_constant_price_without_a_frozen_return():
    mid=np.full(5,100.)
    line=np.array([103.,102.,101.,100.,100.])
    out=converge(mid,line,1,5,np.ones(5,int),1,100.,103.,1)
    assert out[:6]==(0.,1.,0.,0.,0.,3.)
    assert flat_sma(np.full(8,103.),100.)==7


def test_waiting_cancels_if_target_reached_before_pullback():
    ns=10**9
    t=np.arange(7,dtype="int64")*ns
    b=np.array([999,1022,980,987,998,997,990])
    data=t,t,b,b+2,np.ones(len(t),dtype="int32")
    assert wait_for(*data,0,6*ns,100.,1,2.,.6,.5)==(1,-1,ns)
    b[1]=992;b[2]=990;b[3]=996
    assert wait_for(*data,0,6*ns,100.,1,2.,.6,.5)==(3,3*ns,3*ns)


def test_only_confirmed_same_side_turns_enter_the_pivot_history():
    t=np.arange(5,dtype="int64")*10**9
    px=np.array([103.,102.,104.,103.,105.]);di=np.array([1,-1,1,-1,1])
    a=pivots(t,px,di,100.,1)
    assert a[:4]==[2.,3.,2.,1.]
    before=pivots(t[:-1],px[:-1],di[:-1],100.,1)
    assert before[0]==1 and np.isnan(before[3])


def test_future_prints_and_reversal_cannot_change_six_leg_tensor():
    ns=10**9
    t=np.arange(10,dtype="int64")*ns
    b=pd.DataFrame(dict(t=t,seg=1,di=[1,1,-1,-1,1,1,-1,1,-1,-1],batch=1,
                        px=[101.,102.,100.,99.,101.,102.,100.,102.,100.,99.]))
    qty=np.arange(11,dtype="float64")
    def from_prefix(stop):
        return tokens(blocks(b.iloc[:stop]),t[6],1,-1,1.,100.,101.,102.,t[:stop],
                      np.full(stop,.2),t[:stop],qty[:stop+1],qty[:stop+1])
    np.testing.assert_allclose(from_prefix(7),from_prefix(10),equal_nan=True)
    valid=from_prefix(10)[:,0]
    assert valid[-1]==1. and np.isfinite(valid).sum()==3


def test_unknown_future_brick_close_cannot_cancel_an_inflight_market_entry():
    t=np.array([0,10,25,100,110,200,210,300],dtype="int64")*10**6
    bid=np.array([999,989,990,980,981,975,977,977])
    ask=bid+2;seg=np.ones(len(t),dtype=int)
    ds=t,t,bid,ask,seg
    d=t,t,bid/10.,ask/10.,seg
    entry=pay(*d,0,1,t[2],1.,100_000_000,False)
    assert np.isclose(entry[0],-.7) and entry[1:3]==(200_000_000,0)
    old_goal=execute(*ds,0,1,t[2],100.,2.,1.,False,100_000_000)
    assert np.isclose(old_goal[0],-.7) and old_goal[1:]==(200_000_000,0)
    qs,actions=scan(*ds,0,1,t[2],1.)
    assert np.isclose(actions[1,1,0],-.7) and qs[1]>=.7-1e-8
    # At 10 ms the adverse touch is already visible; the 25 ms end is still unknown.
    assert wait_for(*ds,0,t[2],100.,1,2.,.5,0.)==(3,10_000_000,10_000_000)


def test_distinct_edge_visits_require_departure_and_cannot_see_later_acceptance():
    from experiments.sixhour_flow.session_edges import states
    ns=10**9
    t=np.arange(48,dtype="int64")*ns
    mid=np.full(len(t),100.1);mid[0]=97.8;mid[3:38]=102.1
    candidates=t[[1,2,38,39]];seg=np.ones(len(t),dtype="int32")
    x=states(t,mid,seg,0,0,candidates,100.,1)
    assert x[0,:3].tolist()==[1.,-1.,0.] and np.isnan(x[1]).all()
    assert x[2,:3].tolist()==[2.,1.,1.] and np.isnan(x[3]).all()
    np.testing.assert_allclose(states(t[:3],mid[:3],seg[:3],0,0,candidates[:2],100.,1),x[:2],equal_nan=True)
    seg[20:]=2
    assert np.isnan(states(t,mid,seg,0,0,candidates,100.,1)[2:]).all()


def test_adverse_recheck_uses_paid_sides_and_only_releases_reserve_after_visible_recovery():
    from experiments.sixhour_flow.rescue import track,extra
    t=np.array([0,100,150,300,330,400,410,450,500,510,570,620,700,800],dtype="int64")*10**6
    b=np.array([998,998,998,989,982,978,981,984,992,1000,1005,1002,1003,1003])
    ds=t,t,b,b+2,np.ones(len(t),dtype="int32")
    paid,base,terminal,closed,why,signals,lows=track(*ds,0,1,t[-1],1.)
    assert paid==100. and why==1 and terminal==t[9] and closed==610_000_000
    assert np.isclose(base,.5) and signals.tolist()==[t[3],t[7]]
    assert np.isclose(lows[1],-2.2)
    # The price is back at the original paid price while the second entry is in flight.
    late,ex=extra(*ds,signals[1],1,terminal)
    assert ex==650_000_000 and np.isclose(late,0.)
    same=track(*ds,0,1,t[3],1.)
    assert same[4]==0 and same[5].tolist()==[-1,-1]


def test_two_sided_activation_preserves_unordered_packet_and_requires_published_firm_quote():
    from experiments.sixhour_flow.active_break import trigger
    t=np.arange(6,dtype="int64")*10**9
    b=np.array([998,994,1000,1008,1010,1011]);a=np.array([1002,1006,1012,1010,1012,1013])
    ds=t,t,b,a,np.ones(len(t),dtype="int32")
    blank=np.zeros(0,dtype="int64"),np.empty((0,4))
    assert trigger(*ds,*blank,0,t[-1],100.,.5,False)[:3]==(1,t[2],1)
    assert trigger(*ds,*blank,0,t[-1],100.,.5,True)[:3]==(1,t[3],1)
    packet=np.array([[98.9,101.3,99.,101.]])
    assert trigger(*ds,t[1:2],packet,0,t[-1],100.,.5,True)[:3]==(-2,t[1],0)
    assert trigger(*ds,t[1:2],packet,0,t[1],100.,.5,True)[0]==0


def test_first_contact_waves_compare_only_two_confirmed_retreats_strictly_in_the_past():
    from experiments.sixhour_flow.first_waves import wave
    ns=10**9; t=np.arange(11,dtype='int64')*ns
    px=np.array([97.,98.,96.,95.,97.,99.,98.,99.,100.,97.,102.])
    di=np.array([1,1,-1,-1,1,1,-1,1,1,-1,1]);sg=np.ones(11,dtype=int)
    row=wave((t,px,di,sg),t[9],1.,1,1,101.)
    assert row['last_retreat']==1. and row['retreat_change']==-2. and row['n_away']==2
    assert row['n_toward']==1 and np.isnan(row['reach_change'])
    clipped=wave((t[:9],px[:9],di[:9],sg[:9]),t[9],1.,1,1,101.)
    np.testing.assert_allclose(list(row.values()),list(clipped.values()),equal_nan=True)
    # A new reversal exactly at the contact becomes eligible only after it has been published.
    later=wave((t,px,di,sg),t[9]+1,1.,1,1,101.)
    assert later['n_toward']==2 and later['reach_change']==1.
    sg[6:]=2
    missing=wave((t,px,di,sg),t[9],1.,2,1,101.)
    assert np.isnan(missing['retreat_change'])


def test_reflected_level_control_preserves_each_distance_from_current_mid():
    for mid in (99.25,99.8,100.,100.15,100.75):
        for face in (-1,1):
            real=100.;mirror=2*mid-real
            for barrier in (-2.,2.):
                assert np.isclose(face*(real+face*barrier-mid), -face*(mirror-face*barrier-mid))


def test_prior_native_range_respects_publish_time_positive_dwell_and_expired_quotes():
    from experiments.sixhour_flow.edge_first import native_range
    ns=10**9
    t=np.array([-2,1,1,2,4,22],dtype='int64')*ns
    m=np.array([100.,999.,101.1,99.,100.,1000.]);s=np.array([1,1,1,-1,2,2])
    lo,hi,coverage,dwell_lo,dwell_hi=native_range(t,m,s,0,22*ns)
    assert lo==100. and hi==101.1 and dwell_lo==16 and dwell_hi==1
    assert np.isclose(coverage,17/22)
    clipped=native_range(t[:-1],m[:-1],s[:-1],0,22*ns)
    np.testing.assert_allclose([lo,hi,coverage,dwell_lo,dwell_hi],clipped)


def test_effort_counts_each_closed_brick_and_keeps_only_received_prints_in_open_left_window():
    from experiments.sixhour_flow.effort_data import windows
    ns=10**9;st=np.array([0,1,1,2,3],dtype='int64')*ns;qty=np.array([0,6,7,10,12,22]);bt=np.array([0,1,2,4],dtype='int64')*ns
    batch=np.array([0,5,6,9,13]);now=np.array([2*ns],dtype='int64')
    got=windows(st,qty,bt,batch,now,2);assert tuple(v[0] for v in got)==(6,3,2,4)
    cut=windows(st[:4],qty[:5],bt[:3],batch[:4],now,2)
    np.testing.assert_array_equal(got,cut)


def test_phase_paper_policy_cannot_use_same_day_or_future_outcomes():
    from experiments.sixhour_flow.quarter_eval import state_actions
    ds=pd.bdate_range('2026-04-01',periods=10).strftime('%Y-%m-%d').tolist()
    g=pd.DataFrame(dict(date=ds[:8]+[ds[8],ds[8],ds[9]],phase='NY',renko_real_pass_100=[1.]*8+[-1000.]*3,
                        renko_real_reflect_100=[-1.]*8+[1000.]*3))
    a=state_actions(g,'renko')['daily20_phase'];assert a[:8].tolist()==[0]*8 and a[8:].tolist()==[1,1,-1]
    pre=state_actions(g.iloc[:10],'renko')['daily20_phase'];np.testing.assert_array_equal(a[:10],pre)


def test_runner_releases_original_take_only_after_visible_liquidation_price_and_breakeven_uses_paid_entry():
    from experiments.sixhour_flow.frozen_exit import play
    ns=10**9;t=np.arange(9,dtype='int64')*ns;sg=np.ones(len(t),dtype='int32')
    bid=np.array([998,1005,1010,1020,1040,1030,1030,1030,1030]);ds=t,t,bid,bid+2,sg
    fix=play(*ds,0,1,t[-2],100.,2.,False,False);runner=play(*ds,0,1,t[-2],100.,2.,True,False)
    assert np.isclose(fix[0],2.) and np.isclose(runner[0],3.) and runner[2:4]==(3,1)
    bid=np.array([998,1005,1010,1000,998,980,980,980,980]);ds=t,t,bid,bid+2,sg
    be=play(*ds,0,1,t[-2],100.,2.,False,True);fix=play(*ds,0,1,t[-2],100.,2.,False,False)
    assert np.isclose(be[0],0.) and be[2:5]==(3,0,1) and np.isclose(fix[0],-2.)
