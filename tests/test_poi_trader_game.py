"""Observer contract: only revealed machine state and already known execution."""
from contextlib import contextmanager
import copy
from http.client import HTTPConnection
import json
from pathlib import Path
import threading

import numpy as np
import pandas as pd
import pytest

from experiments.poi_trader_v1.execution import simulate_trade
from experiments.poi_trader_v1.game import TraderGame
from experiments.poi_trader_v1.policy import evaluate_contact
from experiments.poi_trader_v1.server import ObserverServer, handler


NS = 1_000_000_000
TICK = 100_000_000
ORIGIN = 1_787_558_400 * NS
CONFIG = json.loads((Path(__file__).resolve().parents[1] / "experiments" /
                    "poi_trader_v1" / "config.json").read_text(encoding="utf-8"))


def make_game(tmp_path, kind="complete", *, poisoned=False, gate="ACCEPTED"):
    destination = tmp_path / (kind + ("_poison" if poisoned else "") + "_" + gate)
    (destination / "scenes").mkdir(parents=True)
    relative = [-100, -80, -70, -55, -50, -30, 0, 1, 3, 3.1, 3.2, 4, 4.2]
    bid = [100.5, 99., 100.5, 99., 100.5, 99., 100.5, 99.8, 99.8, 99.7, 99.7, 98., 97.9]
    if kind == "same_ns":
        relative.insert(7, 0)
        bid.insert(7, 99.8)
    relative += list(range(10, 241, 10))
    bid += [97.9]*(len(relative)-len(bid))
    prices = np.rint(np.asarray(bid)*NS).astype(np.int64)
    q = pd.DataFrame(dict(available_ns=ORIGIN+np.rint(np.asarray(relative)*NS).astype(np.int64),
                         bid_nano=prices, ask_nano=prices+TICK,
                         source_ordinal=np.arange(len(prices), dtype=np.int64),
                         valid=np.ones(len(prices), dtype=bool), epoch=np.ones(len(prices), dtype=np.int64)))
    if kind == "censored":
        q.loc[q.available_ns == ORIGIN+4*NS, "valid"] = False
    visits = [dict(start_ns=ORIGIN-(100-i*25)*NS, end_ns=ORIGIN-(80-i*25)*NS,
                   dwell_seconds=10.) for i in range(3)]
    past = dict(origin_id="known:contact", t_ns=ORIGIN, source_ordinal=6, origin_index=6,
                zone_low_nano=100*NS, zone_high_nano=101*NS, approach_side=-1,
                prior_visits=3, previous_dwell_seconds=10., absence_seconds=30.,
                previous_arrival_ns=ORIGIN-50*NS, previous_departure_ns=ORIGIN-30*NS,
                prior_visits_json=json.dumps(visits))
    coverage = ORIGIN+240*NS
    machine = evaluate_contact(q, past, coverage, CONFIG["policy"])
    assert machine["status"] == "SIGNAL"
    outcomes = {mode: simulate_trade(q, machine["decision_index"], machine["side"], coverage,
                                     CONFIG["execution"], mode, machine["decision_ns"])
                for mode in ("bid", "bbo")}
    if kind == "censored":
        assert all(x["status"] == "CENSORED" for x in outcomes.values())
    else:
        assert all(x["status"] == "COMPLETE" for x in outcomes.values())
    if poisoned:
        q.loc[7:, "bid_nano"] = 500*NS
        q.loc[7:, "ask_nano"] = 500*NS+TICK
        q.loc[7:, "valid"] = False
        machine = {"private_secret": "DO_NOT_EXPOSE_FUTURE_MACHINE"}
        for out in outcomes.values():
            out["entry_price"] = 5555.
            out["exit_price"] = 9999.
            out["net_per_oz"] = 4444.
    packet = dict(past=past, source_offset=0, coverage_end_ns=coverage,
                  machine=machine, portfolio={"bid": gate, "bbo": gate}, outcomes=outcomes,
                  account_context={"bid": {"active_origin_id": "known-earlier-contact"} if gate == "BUSY" else None})
    catalog = dict(protocol=CONFIG, scenes=[dict(id="example", title="Fixed contact", subtitle="Подход снизу")])
    (destination / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    (destination / "summary.json").write_text(json.dumps({"scope": "fixture aggregate"}), encoding="utf-8")
    (destination / "scenes" / "example.json").write_text(json.dumps(packet), encoding="utf-8")
    q.to_parquet(destination / "scenes" / "example.parquet", index=False)
    return TraderGame(destination), packet, q


def without_session(state):
    result = copy.deepcopy(state)
    result.pop("session_id")
    return result


def test_all_initial_payload_ignores_private_machine_future_and_consequences(tmp_path):
    game, _, _ = make_game(tmp_path, "same_ns")
    poison, _, _ = make_game(tmp_path, "same_ns", poisoned=True)
    initial = game.start("example")
    changed = poison.start("example")
    assert without_session(initial) == without_session(changed)
    assert initial["quotes"][-1] == [0., 100.5]
    assert initial["machine"]["status"] == "WATCH"
    assert initial["machine"]["decision_seconds"] is None
    assert initial["machine"]["portfolio_status"] == "NO_SIGNAL"
    assert initial["execution"] == {
        mode: dict(state="NOT_ORDERED", side=0, reason="NO_SIGNAL") for mode in ("bid", "bbo")}
    assert "DO_NOT_EXPOSE_FUTURE_MACHINE" not in json.dumps(changed)


def test_later_same_time_ordinal_is_revealed_only_after_origin(tmp_path):
    game, _, _ = make_game(tmp_path, "same_ns")
    initial = game.start("example")
    assert initial["quotes"][-1] == [0., 100.5]
    assert not any(x["event"] == "REJECTION_PENDING" for x in initial["machine"]["trace"])
    positive = game.advance(initial["session_id"], 1e-9)
    assert positive["quotes"][-1] == [0., 99.8]
    assert positive["machine"]["trace"][-1]["event"] == "REJECTION_PENDING"
    assert positive["execution"]["bid"]["state"] == "NOT_ORDERED"


def test_native_entry_exit_and_profit_are_exposed_only_when_known(tmp_path):
    game, packet, _ = make_game(tmp_path)
    state = game.start("example")
    sid = state["session_id"]
    signal = game.advance(sid, 3)
    assert signal["machine"]["status"] == "SIGNAL"
    assert signal["machine"]["decision_seconds"] == 3
    for mode in ("bid", "bbo"):
        assert signal["execution"][mode]["state"] == "PENDING"
        assert "entry_price" not in signal["execution"][mode]
        assert "exit_price" not in signal["execution"][mode]
        assert "net_per_oz" not in signal["execution"][mode]
    at_latency = game.advance(sid, .1)
    assert at_latency["execution"]["bid"]["state"] == "PENDING"
    entered = game.advance(sid, .1)
    for mode in ("bid", "bbo"):
        trade = entered["execution"][mode]
        assert trade["state"] == "OPEN"
        assert trade["entry_seconds"] == pytest.approx(3.2)
        assert trade["entry_price"] == packet["outcomes"][mode]["entry_price"]
        assert "exit_price" not in trade
        assert "net_per_oz" not in trade
        assert "mae_per_oz" not in trade
        assert "mfe_per_oz" not in trade
    trigger = game.advance(sid, .8)
    assert trigger["execution"]["bid"]["reason"] == "EXIT_PENDING_TAKE"
    assert trigger["execution"]["bid"]["state"] == "OPEN"
    assert "net_per_oz" not in trigger["execution"]["bid"]
    closed = game.advance(sid, .2)
    for mode in ("bid", "bbo"):
        assert closed["execution"][mode]["state"] == "COMPLETE"
        assert closed["execution"][mode]["exit_seconds"] == pytest.approx(4.2)
        assert closed["execution"][mode]["net_per_oz"] == packet["outcomes"][mode]["net_per_oz"]


def test_busy_portfolio_does_not_expose_or_execute_independent_counterfactual(tmp_path):
    game, _, _ = make_game(tmp_path, gate="BUSY")
    initial = game.start("example")
    assert initial["machine"]["portfolio_status"] == "NO_SIGNAL"
    assert "known-earlier-contact" not in json.dumps(initial)
    final = game.advance(initial["session_id"], 240)
    assert final["machine"]["status"] == "SIGNAL"
    assert final["machine"]["portfolio_status"] == "BUSY"
    assert "known-earlier-contact" in final["machine"]["portfolio_description"]
    for trade in final["execution"].values():
        assert trade["state"] == "NOT_ORDERED"
        assert trade["reason"] == "BUSY"
        assert trade["side"] == 0
        assert "entry_price" not in trade and "net_per_oz" not in trade


def test_censored_execution_retains_entry_but_never_invents_profit(tmp_path):
    game, _, _ = make_game(tmp_path, "censored")
    initial = game.start("example")
    open_state = game.advance(initial["session_id"], 3.2)
    assert open_state["execution"]["bid"]["state"] == "OPEN"
    assert "net_per_oz" not in open_state["execution"]["bid"]
    stopped = game.advance(initial["session_id"], .8)
    for trade in stopped["execution"].values():
        assert trade["state"] == "CENSORED"
        assert trade["net_per_oz"] is None
        assert trade["entry_seconds"] == pytest.approx(3.2)
        assert trade["censor_seconds"] == 4
        assert "exit_price" not in trade
    recovered = game.advance(initial["session_id"], 236)
    assert recovered["execution"]["bid"]["state"] == "CENSORED"
    assert recovered["execution"]["bid"]["net_per_oz"] is None


def test_trace_chart_and_receipt_never_include_future_timestamps(tmp_path):
    game, _, _ = make_game(tmp_path)
    state = game.start("example")
    sid = state["session_id"]
    for seconds in (.5, .5, 1, 1, .2, 1):
        state = game.advance(sid, seconds)
        assert all(t <= state["cursor_seconds"] for t, _ in state["quotes"])
        assert all(row["seconds"] <= state["cursor_seconds"] for row in state["machine"]["trace"])
        assert game.receipt(sid)["state"] == state
        assert "outcomes" not in game.receipt(sid)


def test_reset_rewinds_display_in_new_round_without_mutating_old_receipt(tmp_path):
    game, _, _ = make_game(tmp_path)
    initial = game.start("example")
    old_sid = initial["session_id"]
    final = game.advance(old_sid, 240)
    reset = game.reset(old_sid)
    assert reset["session_id"] != old_sid
    assert without_session(reset) == without_session(initial)
    assert game.receipt(reset["session_id"])["actions"] == []
    assert game.receipt(old_sid)["state"] == final
    assert len(game.receipt(old_sid)["actions"]) == 1


@pytest.mark.parametrize("step", [0, -1, True, float("nan"), float("inf"), "1"])
def test_advance_rejects_invalid_clock_updates(tmp_path, step):
    game, _, _ = make_game(tmp_path)
    initial = game.start("example")
    with pytest.raises(ValueError):
        game.advance(initial["session_id"], step)


@contextmanager
def live_server(game):
    server = ObserverServer(("127.0.0.1", 0), handler(game))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def request(address, method, path, data=None, origin=None):
    connection = HTTPConnection(*address, timeout=5)
    try:
        headers = {}
        if origin is not None:
            headers["Origin"] = origin
        body = None if data is None else json.dumps(data)
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_http_private_paths_are_unserved_and_foreign_origin_is_rejected(tmp_path):
    game, _, _ = make_game(tmp_path)
    with live_server(game) as address:
        status, headers, body = request(address, "GET", "/api/scenes")
        assert status == 200 and json.loads(body)["scenes"][0]["id"] == "example"
        assert headers["Cache-Control"] == "no-store"
        assert headers["X-Content-Type-Options"] == "nosniff"
        for path in ("/scenes/example.json", "/scenes/example.parquet", "/catalog.json", "/summary.json",
                     "/private_future.json", "/../scenes/example.json", "/static/../config.json"):
            assert request(address, "GET", path)[0] == 404
        assert request(address, "POST", "/api/session", {"scene_id": "example"},
                       origin="https://foreign.example")[0] == 403
        assert game.sessions == {}
        status, _, body = request(address, "POST", "/api/session", {"scene_id": "example"},
                                  origin="http://%s:%s" % address)
        assert status == 200
        state = json.loads(body)
        assert state["execution"]["bid"]["state"] == "NOT_ORDERED"
        assert "net_per_oz" not in state["execution"]["bid"]
