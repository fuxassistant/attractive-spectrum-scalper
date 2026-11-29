"""Regression checks for executable-side economics, path order and unknown observations."""
import numpy as np
import pandas as pd

from experiments.landmark_level_routes.paths import NS,LAT
from .evaluate import weeks
from .gc_scale import candidates,contact,trigger
from .spot_minutes import first_close_signal,future_bounds
from .spot_native import native_exit
from .calendar_bounds import order_bound
from .reconnect import emergency
from .target_meaning import marks as alternative_marks
from .baskets import find_adds,evaluate as basket_result


def test_future_bar_that_spans_zone_only_proves_an_upper_bound():
    t=np.array([0,1,2],np.int64)
    # Actual observed open, high, low and close are all outside [99.5,100.5].
    v=np.array([[103000,104000,102000,103000],[103000,104000,98000,102000],[102000,103000,101000,102000]])
    lower,upper,overlap,missing,_=future_bounds(t,v,0,3,100000)
    assert (lower,upper,overlap,missing)==(False,True,True,False)
    v[1,3]=100000
    assert future_bounds(t,v,0,3,100000)[0]


def test_missing_minutes_create_an_upper_bound_without_an_observed_contact():
    t=np.array([0,1,3],np.int64);v=np.full((3,4),103000,dtype=np.int64)
    assert future_bounds(t,v,0,4,100000)[:4]==(False,True,False,True)


def test_minute_setup_requires_order_and_a_contiguous_prefix():
    close=np.array([97000,100000,102000,104100,102000,103000],dtype=np.int64)
    t=np.arange(len(close));bars=np.tile(close[:,None],(1,4))
    assert first_close_signal(t,bars,1,6,100000)[:3]==(1,2,4)
    t[3:]+=1
    assert first_close_signal(t,bars,1,7,100000)[2]==-1


def test_native_trigger_is_scale_and_translation_invariant_to_one_mid_tick():
    mid=np.array([1900,2000,2040,2090,2050,2049,2000],np.int64)
    t=np.arange(len(mid),dtype=np.int64)*NS
    seg=np.ones(len(mid),np.int32)
    for m,shift in [(1,0),(2,1500),(5,-3000)]:
        j,sgn,peak=trigger(t,mid*m+shift,seg,0,len(mid),0,2000*m+shift,10*m,1)
        assert (j,sgn,peak)==(4,1,90*m)
        assert trigger(t,mid[:j+1]*m+shift,seg[:j+1],0,j+1,0,2000*m+shift,10*m,1)==(j,sgn,peak)
    seg[3:]=2
    assert trigger(t,mid,seg,0,len(mid),0,2000,10,1)[0]==-1


def test_future_birth_cannot_replace_an_earlier_selected_level():
    existing=(100,"GC",np.array([2000]),np.array([60]))
    future=(300,"GC",np.array([1950]),np.array([60]))
    before=list(candidates({"clock":[existing],"shift":[]},"GC",200,1900,10))
    after=list(candidates({"clock":[existing,future],"shift":[]},"GC",200,1900,10))
    assert before==after==[("clock",1,2000,"mixed")]


def test_spot_depth_and_bbo_mark_returns_can_differ_with_known_native_sides():
    t=np.array([0,LAT,NS,NS+LAT,2*NS,2*NS+LAT],np.int64)
    b=np.array([1020,1020,1004,1001,1000,1000])
    a=b+2;seg=np.ones(len(t),np.int32);book=(t,t,b,a,seg)
    # Short entry sells the bid. The subsequent midpoint contact occurs at one second.
    cash,finished,status,mae=contact(book,b+a,0,4,0,2*NS,-1,2000,10,np.inf)
    assert finished==NS+LAT and status==1 and abs(cash-1.7)<1e-8 and mae>=.2-1e-8
    walk=np.column_stack([b/10.-.05,a/10.+.05])
    payout,finished_spot,status_spot=native_exit(book,walk,0,2*NS,-1,100.,np.inf)
    assert finished_spot==finished and status_spot==status and abs(payout-(cash-.10))<1e-8
    seg[2:]=2
    assert np.isnan(native_exit(book,walk,0,2*NS,-1,100.,np.inf)[0])


def test_unsettled_day_censors_the_week_without_omitting_other_known_fills():
    days=pd.DataFrame(dict(net=[3.,np.nan,5.],known_fill_sum=[3.,2.,5.],attempts=[1,2,1],unknown=[0,1,0]),
                      index=["2026-09-07","2026-09-08","2026-09-14"])
    w=weeks(days)
    assert np.isnan(w.loc["2026-09-07","net"]) and w.loc["2026-09-07","known_net"]==5.
    assert w.loc["2026-09-14","net"]==5.


def test_order_bounds_do_not_impute_returns_for_incomplete_calendar_weeks():
    out=order_bound([9.,np.nan,19.2],3)
    assert (out["low"],out["high"])==(9.,19.2)
    unbounded=order_bound([19.2],3)
    assert unbounded["low"]==-np.inf and unbounded["high"]==np.inf


def test_reconnect_flattens_only_if_the_previous_exit_order_was_not_already_sent():
    t=np.array([0,LAT,NS,NS+LAT//2,NS+2*LAT,2*NS],np.int64)
    b=np.array([1020,1020,1022,1020,1030,1031]);a=b+2
    seg=np.array([1,1,1,-1,2,2],np.int32);book=(t,t,b,a,seg)
    cash,ex,code,_,reconnect_at=emergency(book,0,2*NS,-1,100.,.5,np.inf)
    assert code==3 and reconnect_at==NS+2*LAT and ex==NS+3*LAT
    assert abs(cash+1.2)<1e-8
    b[2]=1004;a[2]=1006
    cash,ex,code,_,_=emergency(book,0,2*NS,-1,100.,.5,np.inf)
    assert code==-3 and ex==-1 and np.isnan(cash)


def test_price_can_cross_a_zone_and_a_print_can_trigger_without_a_midpoint_visit():
    t=np.array([0,LAT,NS,NS+LAT,2*NS,2*NS+LAT],np.int64)
    b=np.array([1020,1020,985,983,980,982]);a=b+2;seg=np.ones(len(t),np.int32)
    # The print occurs between BBO updates. The quote jumps from 102.1 to 98.6.
    cash,ends,outcome=alternative_marks((t,t,b,a,seg),0,2*NS,-1,100.,.5,np.inf,NS-10)
    assert outcome.tolist()==[0,1,1,1]
    assert ends.tolist()==[2*NS+LAT,NS+LAT,NS+LAT,NS+LAT-10]
    np.testing.assert_allclose(cash,[3.6,3.5,3.5,3.3],rtol=0,atol=1e-8)


def test_precontact_add_waits_for_recoil_and_records_post_submission_risk_overshoot():
    t=np.array([0,LAT,NS,2*NS,3*NS,3*NS+LAT,4*NS,4*NS+LAT],np.int64)
    b=np.array([999,999,980,970,975,980,1010,1011]);a=b+1
    seg=np.ones(len(t),np.int32);book=(t,t,b,a,seg)
    direct,recoil=find_adds(book,0,1,100.,4.,4*NS+LAT)
    assert direct==NS and recoil==3*NS
    cash,end,starter,size,fraction,_,at=basket_result(book,0,1,4.,1.1,4*NS+LAT,3,direct,recoil)
    assert end==4*NS+LAT and at==3*NS and starter==.5 and size==1.
    # At decision the entry ask is 97.6, but the delayed fill is 98.1.
    assert np.isclose(fraction,1.025) and np.isclose(cash,.55+3.)


def test_gru_turn_penalty_changes_voluntary_orders_and_preserves_forced_closure():
    from .gru_spot.actor import run_native
    # The first clock offers a small LONG edge and the second a stronger SHORT edge.
    # Cash changes only at native fills and the explicit per-side fee.
    regimes=np.array([[.1,0.],[0.,1.],[0.,1.]])
    emb=np.zeros((3,64))
    emb[:,:2]=regimes
    w1=np.zeros((2,68))
    w1[:,:2]=np.eye(2)
    w2=np.array([[0.,1.],[0.,0.],[1.,0.]])
    b1=np.zeros(2)
    b2=np.zeros(3)
    book=np.tile(np.array([1.,1.,99.9,100.1,99.9,100.1,99.8,100.2,99.9,100.1]),(3,1))
    args=(emb,book,np.ones(3,np.bool_),np.array([1,1,0]),np.ones(3,np.bool_),w1,b1,w2,b2,
          10000.,10000.,0.,2.,.5)
    ordinary=run_native(*args,-1.)
    slowed=run_native(*args,.225)
    np.testing.assert_array_equal(ordinary[-1],[1,-1,0])
    np.testing.assert_array_equal(slowed[-1],[0,-1,0])
    assert np.isclose(ordinary[0],-1.6) and ordinary[1]==4
    assert np.isclose(slowed[0],-.7) and slowed[1]==2


def test_four_week_median_interval_retains_missing_calendar_weeks():
    from .gru_spot.threshold_audit import med_bounds
    assert med_bounds([-10.,5.,30.],4)==(-2.5,17.5)
    assert med_bounds([5.],4)==(-np.inf,np.inf)


def test_fixed_gru_equity_changes_q_coordinate_but_cannot_override_native_margin():
    from .gru_spot.actor import run_native
    emb=np.zeros((2,64))
    book=np.tile(np.array([1.,1.,99.9,100.1,99.9,100.1,99.8,100.2,99.9,100.1]),(2,1))
    w1=np.zeros((1,68)); w1[0,67]=1.
    args=(emb,book,np.ones(2,np.bool_),np.array([1,0]),np.ones(2,np.bool_),
          w1,np.array([1.]),np.array([[0.],[0.],[1.]]),np.array([0.,0.,-1.]))
    actual=run_native(*args,12000.,10000.,0.,1.,.25,.1)
    fixed=run_native(*args,12000.,10000.,0.,1.,.25,.1,None,10000.,10000.)
    insolvent=run_native(*args,50.,10000.,0.,1.,.25,.1,None,12000.,12000.)
    assert actual[1]==2 and fixed[1]==0 and insolvent[1]==0


def test_true_daily_change_references_the_first_closed_minute_and_excludes_the_next_date():
    from .gru_spot.day_feature import DAY,MIN,raw_prefix
    times=np.array([0,MIN,2*MIN,DAY,DAY+MIN],np.int64)
    close=np.array([100.,104.,103.,111.,108.])
    prefix=raw_prefix(times,close+.1,close-.1,close,np.arange(len(close)))
    np.testing.assert_allclose(prefix[:,2],[0.,4.,3.,0.,-3.])
    np.testing.assert_allclose(prefix[:,7],[100.,100.,100.,111.,111.])
    np.testing.assert_allclose((prefix[:,2]-close)/2.,-prefix[:,7]/2.)
    assert np.isnan(prefix[0,4]) and np.isclose(prefix[-1,4],104.1)


def test_boundary_snapshot_keeps_later_packets_out_of_current_prices():
    from .gru_spot.ohlc_sides import snapshot
    ts=np.array([10,20,110,160_000_000_000],dtype=np.int64)
    b=np.array([99.,98.,102.,103.])
    seg=np.array([1,1,-1,2])
    current=np.array([20,109,110,20_000_000_000,160_000_000_001],dtype=np.int64)
    i,known,bid,_=snapshot(ts,b,b+.1,seg,current)
    np.testing.assert_array_equal(known,[True,True,False,False,False])
    np.testing.assert_allclose(bid[:2],[98.,98.])
    assert i[1]==1
    _,older,before,_=snapshot(ts,b,b+.1,seg,current,strict=True)
    assert older[0] and before[0]==99. and before[2]==98.


def test_repricing_fixed_commands_uses_two_units_on_flip_and_preserves_unknown_exit():
    from .gru_spot.close_wait import unchanged_orders
    clocks=pd.DataFrame(dict(day=["2026-01-05"]*3,week=["2026-01-05"]*3,available_ms=[10,20,30],
        previous_position=[0,1,-1],position=[1,-1,0]))
    market=clocks[["day","week","available_ms"]].assign(wait_rule="fixed_0",
        one_bid=[100.,104.,102.],one_ask=[101.,105.,103.],two_bid=[99.5,103.5,101.5],two_ask=[101.5,105.5,103.5])
    v=unchanged_orders("trial",clocks,market).iloc[0]
    assert v.turnover==4 and np.isclose(v.net,-101.+207.-103.-.5)
    market.loc[2,"one_ask"]=np.nan
    v=unchanged_orders("trial",clocks,market).iloc[0]
    assert v.missing==1 and np.isnan(v.net)


def test_cost_hint_clips_to_training_support_without_charging_it_as_a_broker_fee():
    from .gru_spot.fee_context import encode_cost,money
    np.testing.assert_allclose(encode_cost([.1,.20,.225,.25,.4]),[-1.,-1.,0.,1.,1.],atol=1e-7)
    f=pd.DataFrame(dict(decision_bid=[100.,104.],decision_ask=[100.2,104.2],fill_bid=[100.,104.],
        fill_ask=[100.2,104.2],fill_one_bid=[100.,104.],fill_one_ask=[100.2,104.2],
        two_bid=[99.9,103.9],two_ask=[100.3,104.3]))
    cheaper=money(np.array([1,0]),f,.25,np.array([-1.,-1.]))
    costlier=money(np.array([1,0]),f,.25,np.array([1.,1.]))
    assert np.isclose(cheaper["injected_cost"],.40) and np.isclose(costlier["injected_cost"],.50)
    for key in ("gross","spread_cost","depth_cost","commission","native_cost_forecast"):
        assert np.isclose(cheaper[key],costlier[key])
    assert np.isclose(cheaper["gross"]-cheaper["spread_cost"]-cheaper["commission"],3.55)


def test_action_specific_cost_changes_flips_but_preserves_accounted_native_fills():
    from .gru_spot.actor import run_native
    emb=np.zeros((3,64)); emb[0,0]=.7; emb[1,1]=1.
    book=np.tile(np.array([1.,1.,99.9,100.1,99.9,100.1,99.8,100.2,99.9,100.1]),(3,1))
    w=np.zeros((2,68));w[:,:2]=np.eye(2)
    args=(emb,book,np.ones(3,np.bool_),np.array([1,1,0]),np.ones(3,np.bool_),w,np.zeros(2),
          np.array([[0.,1.],[0.,0.],[1.,0.]]),np.zeros(3),10000.,10000.,0.,2.,.25,.225,None,0.,0.)
    cheap=np.full((3,4),.2)
    deep=cheap.copy(); deep[1,2]=.8
    a=run_native(*args,cheap,.225); b=run_native(*args,deep,.225)
    np.testing.assert_array_equal(a[-1],[1,-1,0])
    np.testing.assert_array_equal(b[-1],[1,1,0])
    assert np.isclose(a[0],-1.1) and np.isclose(b[0],-.45)
