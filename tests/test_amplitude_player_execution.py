import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_player_v1 import execution as ex


def series(opens,closes):
    x=np.asarray(opens,float);c=np.asarray(closes,float)
    return pd.DataFrame(dict(minute=np.arange(len(x))+100,open=x,high=np.maximum(x,c)+.10,
                  low=np.minimum(x,c)-.10,close=c,tick_volume=np.arange(len(x))+12))


def order(side=1,stop=97.,target=110.,hold=9):
    return pd.DataFrame([dict(event_id=170,decision_minute=100,fill_minute=100,signal_bar_minute=99,
                 side=side,stop_price=stop,target_price=target,risk_unit=1.,hold_min=hold)])


def typical():
    return series([100,101.05,99.80,100.70,101,101,101,101.9,102,102.4],
                  [101,100.55,100.15,101,100.7,101.1,101.2,101.3,101.8,103])


def test_declines_execute_next_open_and_all_three_enter_at_same_actual_price():
    z=ex.simulate_events(typical(),order());a=z.ledger
    assert z.decisions.gate_minute.iat[0]==101
    assert z.decisions.net_r.iat[0]==pytest.approx(.50)
    assert a.status.tolist()==[1,1,1] and a.entry_price.tolist()==[100]*3
    assert a.hold_min.tolist()==[9,3,2]
    assert list(a.reason)==["timeout","trailing_stop","trailing_stop"]
    assert a.net.to_numpy()==pytest.approx([1.90,.20,-.70])
    assert a.amendments.tolist()==[0,1,1]
    assert a.first_amend_minute.tolist()==[-1,101,101]
    assert a.exit_signal_minute.tolist()==[-1,103,102]
    assert a.favorable.tolist()==[True,True,False]


def test_mirror_direction_preserves_cash_and_stop_priority():
    market=typical();inverse=market.copy()
    inverse[["open","close"]]=200.-market[["open","close"]]
    inverse["high"]=200.-market.low;inverse["low"]=200.-market.high
    a=ex.simulate_events(market,order());b=ex.simulate_events(inverse,order(-1,103.,90.))
    assert a.ledger.net.to_numpy()==pytest.approx(b.ledger.net)
    assert a.ledger.last_stop.to_numpy()==pytest.approx(200.-b.ledger.last_stop)
    assert list(a.ledger.reason)==list(b.ledger.reason)
    assert np.allclose(a.decisions[ex.PROTECTION_FEATURES],b.decisions[ex.PROTECTION_FEATURES],equal_nan=True)


def test_gate_uses_only_available_complete_bars_and_precedes_next_open():
    bars=typical();a=ex.project_decisions(bars,order())
    # The gate remains observed even when no opening or realized outcome follows.
    b=ex.project_decisions(bars.iloc[:1],order())
    pd.testing.assert_frame_equal(a,b)
    lab=ex.simulate_events(bars.iloc[:1],order()).ledger
    assert (lab.status==ex.UNKNOWN).all() and lab.net.isna().all() and lab.filled.all()
    assert lab.fee.isna().all() and lab.strict.isna().all()
    # Replacing the contents of all future rows, including opens, also preserves the gate X.
    alternative=bars.copy();alternative.iloc[1:,1:]=np.nan
    pd.testing.assert_frame_equal(ex.project_decisions(alternative,order()),a)


def test_failed_next_open_amendment_does_not_synthesize_fill_at_the_proposal():
    bars=series([100.,99.4,100.1,100.2],[101.,99.6,100.1,100.2]);a=ex.simulate_events(bars,order(hold=3)).ledger
    assert (a.status==1).all() and (a.hold_min==3).all()
    assert np.allclose(a.net,-.30)
    assert a.amendments.tolist()==[0,0,0] and a.rejections.tolist()==[0,1,1]
    assert np.allclose(a.last_stop,97.)


def test_gate_precedence_no_hindsight_and_gap_not_repaired():
    bars=series([100.,101.,104.],[101.5,103.,104.])
    z=ex.simulate_events(bars,order(target=101.2,hold=2))
    assert z.decisions.gate_status.iat[0]==0 and list(z.ledger.reason)==["target"]*3
    assert z.ledger.net.to_numpy()==pytest.approx([.50]*3)
    assert ex.project_decisions(bars,order(hold=1)).gate_status.iat[0]==0
    q=ex.simulate_events(bars.drop(index=1),order(target=101.2,hold=2))
    assert q.decisions.gate_status.iat[0]==0 and q.ledger.net.isna().all()
    g=ex.simulate_events(bars.iloc[1:],order(hold=2))
    assert g.decisions.gate_status.iat[0]==2 and not g.ledger.filled.any() and (g.ledger.fill_minute==-1).all()
    assert list(g.ledger.reason)==["gap_before_fill"]*3


def test_high_low_do_not_create_a_trailing_decision_and_bound_hidden_price_order():
    bars=series([100.,104.],[104.,104.]);bars.loc[0,["high","low"]]=[108.,97.]
    a=ex.simulate_events(bars,order(stop=90,target=200,hold=1))
    assert a.decisions.gate_status.iat[0]==0
    assert np.allclose(a.ledger.mae_intrabar,3) and np.allclose(a.ledger.mae,0)
    assert np.allclose(a.ledger.intrabar_dd_lower,4) and np.allclose(a.ledger.intrabar_dd_upper,11)
    bars.loc[0,"close"]=100.1
    assert ex.project_decisions(bars,order(stop=90,target=200,hold=2)).gate_status.iat[0]==0


def test_hard_closed_mark_parity_with_historical_contract_and_fee_variants():
    from experiments.amplitude_trailing_v1.spot_bars import exits
    rng=np.random.default_rng(838)
    for side in (1,-1):
        for fee in (0.,.20,.50,.80):
            for h in (3,6,9):
                o=100+rng.normal(size=12);c=o+rng.normal(size=12)
                bars=series(o,c);sl,tp=(98.,102.) if side==1 else (102.,98.)
                expected=exits(bars[ex.BAR_COLS].to_numpy(),0,side,sl,tp,h,-1.,0.,1.,fee)
                z=ex.simulate_events(bars,order(side,sl,tp,h),cost=fee).ledger.iloc[0]
                assert [z.status,z.gross,z.mae,z.giveback,z.hold_min]==pytest.approx(expected[[0,1,2,3,5]])
                assert z.net==pytest.approx(z.gross-fee)


def test_empty_and_invalid_inputs():
    a=ex.simulate_events(typical(),order().iloc[:0])
    assert a.ledger.empty and a.decisions.empty
    with pytest.raises(ValueError,match="hold"):ex.simulate_events(typical(),order(hold=10))
    with pytest.raises(ValueError,match="side"):ex.simulate_events(typical(),order(side=0))
    with pytest.raises(ValueError,match="Duplicate"):ex.simulate_events(typical(),pd.concat([order(),order()]))


def test_gate_projection_never_evaluates_future_cash_and_scoring_requires_its_seal(tmp_path,monkeypatch):
    src=tmp_path/"source";dest=tmp_path/"gate";src.mkdir()
    typical().to_parquet(src/"bars.parquet",index=False);order().to_parquet(src/"events.parquet",index=False)
    def forbidden(*args):raise AssertionError("Gate projection entered payout code")
    with monkeypatch.context() as patch:
        patch.setattr(ex,"_score_arrays",forbidden)
        ex.project_folder(src,dest)
    assert (dest/"decisions.parquet").exists() and (dest/"gate_seal.json").exists()
    assert not (dest/"ledger.parquet").exists()
    with pytest.raises(ValueError,match="Missing frozen"):ex.score_folder(src,dest,tmp_path/"unknown-seal")
    seal=tmp_path/"frozen-choices.json";seal.write_text('{"stop_action":0}')
    ex.score_folder(src,dest,seal)
    pd.testing.assert_frame_equal(pd.read_parquet(dest/"ledger.parquet"),ex.simulate_events(typical(),order()).ledger)


def test_account_check_rejects_source_change_between_gate_and_payout(tmp_path):
    src=tmp_path/"source";dest=tmp_path/"gate";src.mkdir()
    b=typical();b.to_parquet(src/"bars.parquet",index=False);order().to_parquet(src/"events.parquet",index=False)
    ex.project_folder(src,dest)
    b.loc[9,"open"]+=.01;b.to_parquet(src/"bars.parquet",index=False)
    seal=tmp_path/"choices.json";seal.write_text('{"stop_action":1}')
    with pytest.raises(ValueError,match="changed"):ex.score_folder(src,dest,seal)
