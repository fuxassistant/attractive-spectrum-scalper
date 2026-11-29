import numpy as np
import pandas as pd
import pytest

from experiments.poi_exit_reentry.replay import Tape, load_native, replay_origin


S = 10**9


def market(seconds, bids, asks=None, groups=None):
    bids = np.asarray(bids)
    asks = bids + .2 if asks is None else asks
    n = len(bids)
    return Tape(np.rint(np.asarray(seconds)*S).astype('int64'), np.rint(bids*S).astype('int64'),
                np.rint(np.asarray(asks)*S).astype('int64'), np.arange(1,n+1),
                np.arange(11,n+11), np.ones(n, dtype=int) if groups is None else np.asarray(groups))


def run(tape, side=1, exit_px=100., horizon=1, close=200, risk=1., width=2):
    return replay_origin(tape, 0, exit_px, side, risk, width*risk, close*S, [horizon])


def test_post_exit_fresh_and_held_use_distinct_clocks_spread_and_size():
    tape = market([0,.05,.1,.2,12,24,36,48,60],[100,101,102,102.5,103,103,103,103,104])
    same, opp = run(tape)
    assert same['entry_ns'] == S//10 and same['entry_px'] == pytest.approx(102.2)
    assert same['parent_exit_size'] == 1 and same['entry_size'] == 13 and same['terminal_size'] == 9
    assert same['held_terminal'] == 4 and same['pre_fill_held_mfe'] == 2
    assert same['terminal_cash'] == pytest.approx(1.8) and same['mae'] == pytest.approx(.2)
    assert opp['terminal_cash'] == pytest.approx(-2.2) and opp['entry_size'] == 3


def test_stopped_path_cannot_recover_clean_hit_and_cash_uses_delayed_fill():
    tape = market([0,.1,.2,.3,.5,.6,12,24,36,48,60],[100,100,99,98,105,105,105,105,105,105,105])
    same, _ = run(tape)
    assert [same['clean_1r'],same['clean_2r'],same['clean_4r']] == [0,0,0]
    assert same['bracket_kind_1r'] == 'stop' and same['bracket_exit_ns_1r'] == 300_000_000
    assert same['bracket_cash_1r'] == pytest.approx(-2.2) and same['bracket_mae_1r'] == pytest.approx(2.2)
    assert same['mfe'] == pytest.approx(4.8)


def test_clean_barrier_known_if_future_horizon_censored_and_width_changes_result():
    tape = market([0,.1,.2,.3,.4,.5,40],[100,100,99,103,103,103,110],groups=[1,1,1,1,1,1,2])
    same, _ = run(tape)
    assert np.isnan(same['terminal_cash']) and np.isnan(same['mfe'])
    assert same['clean_4r'] == 0 and same['parent_clean_1r'] == 1
    assert np.isnan(same['parent_clean_4r']) and same['bracket_kind_1r'] == 'stop'


def test_trigger_before_gap_is_known_but_later_fill_unknown():
    tape=market([0,.1,.2,.23,20],[100,100,103,106,130],groups=[1,1,1,1,2])
    same,_=run(tape)
    assert same['clean_2r'] == 1 and same['bracket_kind_2r']=='unknown'
    assert np.isnan(same['bracket_cash_2r']) and same['bracket_exit_ns_2r']==-1


def test_terminal_clock_and_opening_latency_respect_session_and_quote_wait():
    tape=market([0,1.01,12,24,36,48,60],[100,99,101,101,101,101,101])
    same,_=run(tape)
    assert same['entry_ns']==-1 and same['held_terminal']==1 and np.isnan(same['terminal_cash'])
    session,_=run(tape,close=59)
    assert session['support_reason']=='session_end' and np.isnan(session['held_terminal'])


def test_reflected_sell_and_parent_fill_mismatch():
    tape=market([0,.1,.2,.3,12,24,36,48,60],[99.8,99.8,98,97,96,96,96,96,96])
    same,_=run(tape,side=-1)
    assert same['entry_px']==pytest.approx(99.8) and same['terminal_cash']==pytest.approx(3.6)
    assert same['clean_1r']==1 and same['bracket_cash_1r']==pytest.approx(2.6)
    with pytest.raises(ValueError,match='parent exit'):
        run(tape,side=-1,exit_px=99.8)


def test_tied_publications_collapse_and_invalid_bundles_epoch_and_gaps_split(tmp_path):
    timestamps=np.array([0, 1, 1, 2, 2, 3, 4, 5, 21])*S
    b=np.arange(len(timestamps))+100
    raw=pd.DataFrame(dict(available_ns=timestamps,bid_nano=b*S,ask_nano=(b+1)*S,
                          bid_size=np.ones(len(b)),ask_size=np.ones(len(b)),
                          valid=[True,True,True,False,True,True,True,True,True],
                          epoch=[0,0,0,0,0,0,1,1,1]))
    source=tmp_path/'quotes.parquet'
    raw.to_parquet(source,index=False)
    day=load_native(source,0,21*S)
    assert list(day.t//S)==[0,1,2,3,4,5,21]
    assert day.bid[1]==102*S and day.group[2]==-1
    assert day.group[0]==day.group[1] and day.group[1]!=day.group[3]
    assert day.group[3]!=day.group[4] and day.group[5]!=day.group[6]


def test_preprogrammed_timer_beats_target_order_still_in_flight():
    day=market([0,.1,12,24,36,48,59.95,60,60.08],[100,100,100,100,100,100,103,99,104])
    same,_=run(day)
    assert same['clean_2r']==1 and same['bracket_kind_2r']=='timer'
    assert same['bracket_cash_2r']==pytest.approx(-1.2)
    assert same['bracket_exit_ns_2r']==60*S


def test_incomplete_timer_fill_can_still_resolve_absent_barrier():
    day=market([0,.1,12,24,36,48,59,61.3],[100,100,100,100,100,100,100,101])
    same,_=run(day)
    assert same['support_reason']=='timer_wait' and np.isnan(same['terminal_cash'])
    assert same['clean_1r']==0 and np.isnan(same['bracket_cash_1r'])
