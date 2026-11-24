import numpy as np
import pytest

from experiments.amplitude_oracle_v1.repeat import NS, replay_game, summarize_game


CFG = {"entry_ttl_s":120,"max_gap_s":5,"latency_ms":100,"fee":.30,
       "strict":{"min_net_R":.5,"max_mae_R":.75,"max_giveback_R":1},
       "favorable":{"min_net_exclusive_R":0,"max_mae_R":1.5,"max_giveback_R":2}}
PLAN = np.array([1,100,0,104,98,540,0,0], dtype=float)


def sample(changes, *, cfg=CFG, allow=lambda arm:True):
    ts = np.arange(550,dtype="int64")*NS
    mid = np.full(len(ts),101.,dtype=float)
    for time, price in changes.items():
        mid[time] = price
    return replay_game(ts,mid,mid,0,PLAN,cfg,allow)


def test_one_loss_then_recovery_with_no_overlap_and_account_risk():
    rows = sample({1:100,3:98,5:100,6:104})
    assert [r["status"] for r in rows] == ["COMPLETE","COMPLETE","NO_ENTRY"]
    assert rows[1]["arm_ns"] == rows[0]["exit_ns"]+NS
    assert rows[2]["arm_ns"] == rows[1]["exit_ns"]+NS
    for r in rows[:2]:
        assert r["arm_ns"] < r["entry_ns"] <= r["exit_ns"] <= 540*NS
    first = summarize_game(rows,"FIRST_ONLY",2,CFG)
    halt = summarize_game(rows,"STOP_AFTER_FIRST_LOSS",2,CFG)
    repeat = summarize_game(rows,"REPEAT",2,CFG)
    assert first["game_net"] == halt["game_net"] == pytest.approx(-2.3)
    assert repeat["game_net"] == pytest.approx(1.4)
    assert repeat["game_mae"] == pytest.approx(2.6)
    assert repeat["game_drawdown"] == pytest.approx(3.3)
    assert not repeat["strict_ok"] and repeat["favorable_ok"]


def test_game_deadline_applies_to_actual_fill_and_round_trip():
    rows = sample({538:100},cfg={**CFG,"entry_ttl_s":600})
    assert len(rows) == 1
    assert rows[0]["entry_ns"] == int(538.1*NS)
    assert rows[0]["exit_ns"] == 540*NS
    assert rows[0]["hold_s"] == pytest.approx(1.9)


def test_unknown_rearm_does_not_censor_first_only_or_realized_prefix_loss():
    rows = sample({1:100,3:98},allow=lambda arm: True if arm == 0 else None)
    result = summarize_game(rows,"REPEAT",2,CFG)
    assert result["status"] == "UNKNOWN" and result["completed_trades"] == 1
    assert np.isnan(result["game_net"]) and result["strict_ok"] is None
    for policy in ("FIRST_ONLY","STOP_AFTER_FIRST_LOSS"):
        assert summarize_game(rows,policy,2,CFG)["status"] == "KNOWN"


def test_known_disabled_rearm_and_ineligible_never_pool_with_no_fill():
    rows = sample({1:100,3:104},allow=lambda arm: arm == 0)
    result = summarize_game(rows,"REPEAT",2,CFG)
    assert result["status"] == "KNOWN" and result["end_reason"] == "REARM_DISABLED"
    assert result["game_net"] == pytest.approx(3.7)
    empty = summarize_game([],"REPEAT",np.nan,CFG)
    assert empty["status"] == "INELIGIBLE" and empty["favorable_ok"] is None
    no_fill = summarize_game(sample({}),"REPEAT",2,CFG)
    assert no_fill["status"] == "KNOWN" and no_fill["game_net"] == 0
