import numpy as np

from experiments.poi_persistence.replay import NS, Book, add, bracket, confirmed_signal, retry, risk_qty
from experiments.poi_persistence.depth import reconstruct
from experiments.poi_persistence.reserve import reserve_quantity


def test_reclaim_requires_three_supported_samples_and_competes_with_acceptance():
    sec=np.arange(1,8)*NS
    mid=np.array([100.5,100.5,99.7,99.7,99.7,100.5,100.5])
    assert confirmed_signal(sec,mid,np.ones(7,bool),0,7*NS,100.,1,.2)==("acceptance",5*NS)
    ok=np.ones(7,bool);ok[3]=False
    assert confirmed_signal(sec,mid,ok,0,7*NS,100.,1,.2)==("unknown",4*NS)
    assert confirmed_signal(sec,200-mid,np.ones(7,bool),0,7*NS,100.,-1,.2)==("acceptance",5*NS)


def test_gap_loss_curbs_doubling_and_cash_does_not_reset():
    assert risk_qty(2,1.,-1.)==2
    assert risk_qty(2,1.,-1.01)==1
    assert risk_qty(2,1.,-2.1)==0


def test_bracket_uses_side_quote_and_latency_and_preserves_gap_loss():
    t=np.array([0,NS,NS+100_000_000,2*NS])
    mark=np.array([100.,98.8,98.3,101.])
    result=bracket(t,mark,50_000_000,99.,102.,1,2*NS,100_000_000)
    assert result==("stop",NS,2,98.3)


def test_two_lot_retry_requires_displayed_depth_for_entry_and_liquidation():
    times=np.arange(9)*100_000_000
    bid=np.array([100.,100.,100.,100.,102.5,102.2,102.2,102.2,101.])
    ask=bid+.2
    depth=np.full(len(bid),2)
    book=Book(times,bid,ask,depth.copy(),depth.copy())
    r=dict(risk=1.,side=1,initial_pnl=-1.,min_mark=-1.3,qty=0,incremental_pnl=0.)
    ok=retry(r.copy(),book,1,2,0,times[-1],times[1])
    assert ok["qty"]==2 and ok["reason"]=="target"
    np.testing.assert_allclose(ok["pnl"],3.)
    book.bidsize[5]=1
    too_thin=retry(r.copy(),book,1,2,0,times[-1],times[1])
    assert too_thin["reason"]=="exit_depth" and np.isnan(too_thin["pnl"])
    book.asksize[1]=1
    missing=retry(r.copy(),book,1,2,0,times[-1],times[1])
    assert missing["reason"]=="entry_depth" and np.isnan(missing["pnl"])


def test_add_already_in_transit_flattens_on_original_latched_stop():
    times=np.arange(12)*100_000_000
    bid=np.array([100.,100.2,100.6,100.6,98.7,98.2,98.1,97.8,98.,98.,98.,98.])
    depth=np.full(len(times),3)
    book=Book(times,bid,bid+.1,depth,depth)
    r=dict(risk=1.,side=1,paid=100.,high=102.,low=100.,min_mark=-1.9,
           fill_ns=0,initial_trigger_ns=times[4],initial_end_ns=times[6],
           initial_reason="stop",initial_pnl=-1.9)
    res=add(r,book,times[3],times[-1],200_000_000)
    assert res["entry_ns"]==times[5] and res["action_exit_ns"]==times[7]
    assert res["initial_end_ns"]<res["action_exit_ns"]
    np.testing.assert_allclose(res["pnl"],-2.4)


def test_raw_depth_two_units_after_cancel_and_modify():
    # Bid 100 x 1, bid 99.9 x 3, ask 100.2 x 1, ask 100.4 x 4.
    # Next quote removes the 99.9 level then moves the second ask to 100.3.
    action=np.frombuffer(b"AAAACM",dtype=np.uint8)
    side=np.frombuffer(b"BBAABA",dtype=np.uint8)
    tick=100_000_000
    px=np.array([1000,999,1002,1004,999,1003])*tick
    size=np.array([1,3,1,4,3,4]);oid=np.array([11,12,13,14,12,14])
    bid,ask=reconstruct(action,side,px,size,oid,np.array([3,5]),
                 np.full(2,1000*tick),np.full(2,1002*tick),np.ones(2,int),np.ones(2,int))
    assert bid.tolist()==[9995*tick//10,-1]
    assert ask.tolist()==[1003*tick,10025*tick//10]


def test_slippage_reserve_charges_each_lot_and_preserves_chronological_funding():
    cash=np.array([-2.,-1.,-.10,1.])
    np.testing.assert_array_equal(reserve_quantity(cash,np.ones(4),.425),[0,1,2,2])
