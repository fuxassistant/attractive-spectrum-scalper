import json
import numpy as np
import pandas as pd
import pytest
from experiments.scenario_lab_v1.regime import regime_card, RANGE, UP
from experiments.scenario_lab_v1.scenarios import library, simulate
from experiments.scenario_lab_v1.synth import synthetic_day
from experiments.scenario_lab_v1.manager import run_manager, ManagerConfig
from experiments.scenario_lab_v1.run import sign_null, read_config

CFG = read_config()


def _tape(world='regime', seed=3):
    return synthetic_day(world, seed, CFG, date='t', day_index=0)[0]


def test_regime_card_is_prefix_invariant():
    tape = _tape()
    full = regime_card(tape.mid, tape.ok, m=1.6, h_min=2.0)
    cut = 30000
    part = regime_card(tape.mid[:cut], tape.ok[:cut], m=1.6, h_min=2.0)
    for key in ('regime', 'pivots', 'dir', 'top', 'bot', 'h', 'open_leg'):
        a, b = np.asarray(full[key][:cut], float), np.asarray(part[key], float)
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)])


def test_pivot_is_known_only_after_opposite_threshold():
    up = np.linspace(100, 105, 51); down = np.linspace(105, 102, 31)[1:]
    mid = np.r_[np.full(130, 100.0), up, down]
    card = regime_card(mid, np.ones(len(mid), bool), m=0.0, h_min=2.0, warm=5)
    pc = card['pivots']
    confirm = np.flatnonzero(np.diff(pc) > 0) + 1
    # first pivot: the low at 100 confirmed when price reached 102; second: high 105 confirmed at <= 103
    second = confirm[1]
    assert mid[second] <= 103.0 + 1e-9 and mid[second - 1] > 103.0
    assert card['p3'][second] == pytest.approx(105.0)


def test_range_is_recognized_on_clean_oscillation():
    t = np.arange(4000)
    mid = 100 + 3 * np.sign(np.sin(t / 150)) * np.minimum(1, np.abs(np.sin(t / 150)) * 3)
    card = regime_card(mid, np.ones(len(mid), bool), m=0.0, h_min=2.0, warm=5)
    late = card['regime'][3000:]
    assert (late == RANGE).mean() > 0.9


def test_trend_is_recognized_on_staircase():
    t = np.arange(6000)
    mid = 100 + t * 0.01 + 3 * np.sin(t / 100)
    card = regime_card(mid, np.ones(len(mid), bool), m=0.0, h_min=2.0, warm=5)
    assert (card['regime'][4000:] == UP).mean() > 0.9


def test_shadow_trades_are_consistent_and_non_overlapping():
    tape = _tape()
    lib = library(CFG['scales'])
    card = regime_card(tape.mid, tape.ok, m=1.6, h_min=2.0)
    fee = CFG['fee_roundtrip_per_oz']
    for s in [x for x in lib if x.name.startswith('slow:')]:
        f = simulate(s, tape, card, fee, price_basis='bbo')
        if not len(f):
            continue
        assert (f.exit_s > f.entry_s).all()
        assert (f.entry_s >= tape.trade_start).all() and (f.entry_s <= tape.trade_end).all()
        assert (f.entry_s.to_numpy()[1:] >= f.exit_s.to_numpy()[:-1]).all()
        expect = f.side * (f.exit_px - f.entry_px) - fee
        assert np.allclose(expect, f.net)
        # Entry uses the latency fill (synthetic: next second) on the paying side.
        e = f.entry_s.to_numpy()
        px = np.where(f.side > 0, tape.ask_fill[e], tape.bid_fill[e])
        assert np.allclose(px, f.entry_px)


def test_manager_uses_only_matured_feedback():
    ns = 10**9
    rows = []
    # Scenario A: first trade is a huge win that exits AFTER the next A entry.
    rows.append(dict(scenario='A', date='d', entry_ns=0, exit_ns=1000 * ns, net=100.0, gross_mid=0.0))
    for k in range(1, 40):
        rows.append(dict(scenario='A', date='d', entry_ns=10 * k * ns, exit_ns=(10 * k + 5) * ns, net=-1.0, gross_mid=0.0))
    t, _ = run_manager(pd.DataFrame(rows), ManagerConfig(n_min=1, kill=False))
    # Before t=1000 s the big win is not matured, so all losses keep A inactive.
    early = t[(t.entry_ns < 1000 * ns) & (t.entry_ns > 0)]
    assert not early.taken.any()
    assert early.lcb_at_entry.iloc[-1] < 0
    # After the win matures it enters the memory (the mean jumps above the loss level).
    late = t[t.entry_ns > 1000 * ns]
    assert late.empty or late.lcb_at_entry.iloc[0] > early.lcb_at_entry.iloc[-1]


def test_gambler_never_overlaps_positions():
    ns = 10**9
    rows = [dict(scenario=s, date='d', entry_ns=k * ns, exit_ns=(k + 7) * ns, net=0.1, gross_mid=0.0)
            for k in range(0, 100, 3) for s in ('A', 'B')]
    t, _ = run_manager(pd.DataFrame(rows), ManagerConfig(gate=False))
    real = t[t.taken].sort_values('entry_ns')
    assert (real.entry_ns.to_numpy()[1:] >= real.exit_ns.to_numpy()[:-1]).all()


def test_sign_null_keeps_magnitudes_and_spreads():
    tape = _tape('null', 5)
    tape.ok[5000:5100] = False
    nl = sign_null(tape, 1)
    ok = tape.ok & np.roll(tape.ok, 1)
    ok[0] = False
    a = np.abs(np.diff(tape.mid))[ok[1:]]
    b = np.abs(np.diff(nl.mid))[ok[1:]]
    assert np.allclose(a, b)
    assert np.allclose((nl.ask - nl.bid)[tape.ok], (tape.ask - tape.bid)[tape.ok])
    assert nl.mid[5100] == pytest.approx(tape.mid[5100])


def test_mid_execution_ignores_spread_for_entries_stops_and_feedback():
    from dataclasses import replace
    from experiments.scenario_lab_v1.run import shadow
    tape = _tape()
    cfg = {**CFG, 'execution_price_basis': 'mid', 'fee_roundtrip_per_oz': 0.0}
    lib = library(cfg['scales'])
    original = shadow(tape, cfg, lib)
    assert len(original)>10
    # Very wide synthetic quotes change neither mid decisions nor stop/breakeven
    # execution; adding costs back to old trades would fail this comparison.
    widened = replace(tape, bid=tape.bid-10, ask=tape.ask+10,
                      bid_fill=tape.bid_fill-10, ask_fill=tape.ask_fill+10)
    alternate = shadow(widened, cfg, lib)
    columns = ['scenario','entry_s','exit_s','side','entry_px','exit_px','net','reason']
    pd.testing.assert_frame_equal(original[columns],alternate[columns],atol=1e-9,rtol=0)
    e=original.entry_s.to_numpy()
    assert np.allclose(original.entry_px,((tape.ask_fill+tape.bid_fill)/2)[e])
    assert np.allclose(original.net,original.side*(original.exit_px-original.entry_px))
    assert (original.entry_spread==0).all() and (original.fee_charged_per_oz==0).all()
    a,_=run_manager(original,ManagerConfig())
    b,_=run_manager(alternate,ManagerConfig())
    assert np.array_equal(a.taken,b.taken)


def test_mid_rejects_charging_reference_fee():
    tape=_tape()
    sc=library(CFG['scales'])[0]
    card=regime_card(tape.mid,tape.ok,m=.8,h_min=1.)
    with pytest.raises(ValueError,match='zero costs'):
        simulate(sc,tape,card,.3,price_basis='mid')
