import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import Tape
from experiments.poi_selfcrit_90.economics import branch_rows, ledger
from experiments.poi_route_risk.prepare import NS


def tape(mark, qty=2, groups=None):
    b = np.round(np.asarray(mark)*NS).astype(np.int64)
    size = np.full(len(b), qty)
    t = NS + np.arange(len(b))*100_000_000
    return Tape(t, b, b+100_000_000, size, size, np.zeros(len(b)) if groups is None else np.array(groups))


def run(q, side=1, times=(0,)):
    basis = (q.bid if side==1 else q.ask)[0]/NS
    return branch_rows(q, NS, basis, side, .5, 15*NS, times, horizon_ns=600_000_000)


def test_holding_and_reversal_use_native_sides_and_fresh_wait():
    q = tape([10,9.9,9.7,9.4,9.3,9.4,9.4])
    r = run(q)[0]
    assert r['cap_trigger_ns'] == q.t[3]
    assert r['cap_exec_ns'] == q.t[4]
    assert np.isclose(r['hold_inc'], -.7)
    assert r['decision_fill_ns'] == q.t[1]
    assert np.isclose(r['close_inc'], -.1)
    assert np.isclose(r['fresh_pnl'], .4)
    assert np.isclose(r['reverse_inc'], .3)


def test_single_lot_reverses_only_to_flat():
    r = run(tape([10]*7,qty=1))[0]
    assert r['reverse_open'] == False
    assert r['reverse_inc'] == r['close_inc']
    assert r['reverse_exit_ns'] == r['decision_fill_ns']


def test_gap_before_stop_fill_censors_hold_but_preserves_earlier_close():
    r = run(tape([10,10,9.4,9.3,9.2,9.1,9], groups=[1,1,1,2,2,2,2]))[0]
    assert r['cap_kind'] == 'unknown'
    assert np.isnan(r['hold_inc'])
    assert r['close_inc'] == 0


def test_short_slippage_uses_ask():
    r = run(tape([10,10.2,10.5,11,11,11,11]),-1)[0]
    assert np.isclose(r['hold_inc'],-1)
    assert np.isclose(r['close_inc'],-.2)


def test_account_freezes_uncertain_day_and_does_not_invent_pnl():
    d = pd.DataFrame(dict(date=['d','d','d','d','e'],decision_ns=[10,20,30,35,40],
                          parent_cash=[1.,2.,np.nan,1.,1.],extension=[0.,0.,0.,0.,0.],
                          exit_time=[25,25,-1,38,50]))
    v = ledger(d)
    assert v.disposition.tolist() == ['known','displaced','unknown','frozen','known']
    assert v.cash_known.sum() == 2


def test_event_action_uses_exact_published_ns_and_cannot_override_trigger():
    q = tape([10,10,10.2,9.4,9.3,9.5,9.7])
    for when,live in [(NS+100_000_001,True),(NS+300_000_000,False)]:
        r = branch_rows(q,NS,10,1,.5,15*NS,lags=(),horizon_ns=600_000_000,event_ns=when)[0]
        assert r["protected_live"]==live
        assert r["decision_fill_ns"] == (NS+300_000_000 if live else -1)
        assert r["checkpoint_ns"] == when
