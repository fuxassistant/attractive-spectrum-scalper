"""Recorded-market game contracts: visible prefix, fixed decisions, delayed labels."""
from __future__ import annotations

import hashlib
import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

from experiments.opening_potential_v1.targets import ACTIONS, NS, evaluate_origin, quote_arrays
from experiments.trader_replay_v1.game import ReplayGame, encoded, normalize_action, prefix_chart, sha, write_json
from experiments.trader_replay_v1.server import handler


ORIGIN = 1_000 * NS
P = [.24, .13, .08, .12, .19, .07, .17]


def _quotes(kind="excursion"):
    seconds = np.arange(-60, 304, dtype=np.int64)
    bid = np.full(len(seconds), 100 * NS, dtype=np.int64)
    if kind == "excursion":
        bid[seconds >= 20] = 101_200_000_000
        bid[seconds >= 50] = 98_600_000_000
        bid[seconds >= 100] = 102_200_000_000
    return pd.DataFrame({"available_ns": ORIGIN + seconds * NS, "bid_nano": bid,
                         "ask_nano": bid + 100_000_000, "valid": True, "epoch": np.int64(0)})


def _fixture(directory, *, leg_side=1, quotes=None):
    """Small real tape and native targets; only model forecasts are a test stub."""
    directory.mkdir(parents=True, exist_ok=True)
    quotes = _quotes() if quotes is None else quotes
    native = evaluate_origin(quote_arrays(quotes),
                             {"t_ns": ORIGIN, "side": leg_side, "amplitude": 2., "origin_id": "test-origin"},
                             int(quotes.available_ns.max()) + 1)
    for target in native:
        if not target["full_horizon_known"]:
            target["retention_state_index"] = -1
        elif not target["gain1_reached"]:
            target["retention_state_index"] = 0
        else:
            target["retention_state_index"] = (1 + 2 * int(target["return_through_zero_after_gain1"])
                                                 + int(target["retention_after_gain1"]))
    features = {"x_place_profile_two_mid_dwell_s": 120., "x_place_order_two_completed": 3.,
                "x_geometry_example": .4}
    cards = [{"action_id": a, "physical_side": leg_side if a.startswith("continuation") else -leg_side,
              "take_R": 1 if a.endswith("1r") else 2, "expected_clean_R": .15,
              "expected_economic_R": -.08, "first_event_time_probabilities": P,
              "gain_return_retention_probabilities": [.2] * 5} for a in ACTIONS]
    packet = {
        "past": {"t_ns": str(ORIGIN), "origin_id": "test-origin", "date": "1970-01-01", "symbol": "GC_TEST",
                 "side": leg_side, "phase": "DRIVE", "amplitude": 2., "known_depth": .1,
                 "anchor_price": 98. if leg_side == 1 else 102., "extreme_price": 100.,
                 "anchor_ns": str(ORIGIN - 60 * NS), "extreme_ns": str(ORIGIN - 10 * NS),
                 "recognized_ns": str(ORIGIN - 5 * NS), "risk_per_oz": 1., "place_bin_nano": 100 * NS,
                 "clock_bucket": "test", "clock_time_ny": "00:00"},
        "features": features, "feature_digest": hashlib.sha256(encoded(features).encode()).hexdigest(),
        "predictions": cards, "targets": native, "selection": "synthetic test fixture",
    }
    quotes.to_parquet(directory / "scene_01.parquet", index=False)
    write_json(directory / "scene_01.json", packet)
    write_json(directory / "catalog.json", {"scenes": [{"id": "scene_01", "title": "test", "side": leg_side}],
                                            "protocol": {"horizon_seconds": 300}})
    write_json(directory / "manifest.json", {"models_sha256": "test-model-digest",
               "scenes": [{"id": "scene_01", "packet_sha256": sha(directory / "scene_01.json"),
                           "quotes_sha256": sha(directory / "scene_01.parquet")}]})
    return ReplayGame(directory)


def _start(game, action="continuation_1r"):
    state = game.start("scene_01")
    return game.action(state["session_id"], "semantic", action_id=action)


def _without_session(state):
    return {k: v for k, v in state.items() if k != "session_id"}


def test_loss_exploration_is_reproducible_in_export_without_rewriting_forecast(tmp_path):
    game = _fixture(tmp_path / 'lab-journal')
    state = _start(game); sid = state['session_id']
    game.advance(sid, 303)
    lab = game.loss(sid, [1, 2, 3, 4, 3, 2, 1], learning_rate=.3, focus_index=3)
    receipt = game.receipt(sid)
    assert receipt['log'][-1]['kind'] == 'loss_lab'
    assert receipt['log'][-1]['gradient'] == lab['gradient']
    assert receipt['log'][-1]['probabilities'] == lab['probabilities']
    assert receipt['frozen_predictions'] == state['predictions']
    assert receipt['baseline_loss']['probabilities'] != lab['probabilities']


@pytest.mark.parametrize("leg_side", [-1, 1])
@pytest.mark.parametrize("physical_side", [-1, 1])
@pytest.mark.parametrize("take_R", [1, 2])
def test_semantic_and_direct_buttons_are_the_same_fixed_action(tmp_path, leg_side, physical_side, take_R):
    action_id = ("continuation_" if physical_side == leg_side else "counter_") + f"{take_R}r"
    assert normalize_action(leg_side, "semantic", action_id=action_id) == action_id
    assert normalize_action(leg_side, "direct", side=physical_side, take_R=take_R) == action_id
    semantic = _fixture(tmp_path / "semantic", leg_side=leg_side)
    direct = _fixture(tmp_path / "direct", leg_side=leg_side)
    a = _start(semantic, action_id)
    b0 = direct.start("scene_01")
    b = direct.action(b0["session_id"], "direct", side=physical_side, take_R=take_R)
    da, db = dict(a["decision"]), dict(b["decision"])
    da.pop("mode"); db.pop("mode")
    assert da == db
    assert da["physical_side"] == physical_side
    assert da["take_price"] == 100 + physical_side * take_R
    assert da["stop_price"] == 100 - physical_side
    a = semantic.advance(a["session_id"], 303)
    b = direct.advance(b["session_id"], 303)
    assert a["outcome"] == b["outcome"]
    assert a["lab"] == b["lab"]


@pytest.mark.parametrize("cursor", [0, 8.5, 25, 65, 179.25, 299.5])
def test_arbitrary_unseen_tape_changes_cannot_change_visible_state(tmp_path, cursor):
    before = _quotes()
    changed = before.copy()
    future = changed.available_ns > ORIGIN + round(cursor * NS)
    # Enormous alternating prices, missing support, different epoch and path labels
    # remain entirely outside the revealed prefix. Native teachers are recomputed.
    changed.loc[future, "bid_nano"] = np.where(np.arange(future.sum()) % 2, 500 * NS, 2 * NS)
    changed.loc[future, "ask_nano"] = changed.loc[future, "bid_nano"] + 100_000_000
    changed.loc[future, "epoch"] = 5
    original = _fixture(tmp_path / "original", quotes=before)
    replacement = _fixture(tmp_path / "replacement", quotes=changed)
    a, b = _start(original), _start(replacement)
    if cursor:
        a, b = original.advance(a["session_id"], cursor), replacement.advance(b["session_id"], cursor)
    assert _without_session(a) == _without_session(b)
    assert max(p["seconds"] for p in a["prices"]) <= cursor
    assert a["outcome"] is None
    assert a["lab"] is None
    assert a["comparison"] == []


def test_chart_aggregates_prefix_before_intrabar_extrema():
    quotes = _quotes("flat")
    quotes.loc[quotes.available_ns == ORIGIN + 2 * NS, ["bid_nano", "ask_nano"]] = [999 * NS, 1000 * NS]
    points, candles = prefix_chart(quotes, ORIGIN, 1.5)
    assert max(p["price"] for p in points if p["price"] is not None) == 100
    assert max(c["high"] for c in candles) == 100
    assert not candles[-1]["closed"]
    revealed, _ = prefix_chart(quotes, ORIGIN, 2)
    assert max(p["price"] for p in revealed if p["price"] is not None) == 999


def test_decision_is_frozen_and_advancement_requires_open_or_wait(tmp_path):
    game = _fixture(tmp_path)
    initial = game.start("scene_01")
    sid = initial["session_id"]
    with pytest.raises(ValueError):
        game.advance(sid, 1)
    selected = game.action(sid, "direct", side=1, take_R=1)
    with pytest.raises(ValueError):
        game.action(sid, "direct", side=-1, take_R=2)
    advanced = game.advance(sid, 100)
    with pytest.raises(ValueError):
        game.action(sid, "wait")
    assert advanced["decision"] == selected["decision"]
    assert advanced["past"] == initial["past"]
    assert advanced["predictions"] == initial["predictions"]
    assert game.receipt(sid)["feature_digest"] == initial["past"]["feature_digest"]


@pytest.mark.parametrize("step", [-1, 0, 304, True, float("nan"), float("inf"), "3"])
def test_invalid_advance_never_mutates_round(tmp_path, step):
    game = _fixture(tmp_path)
    state = _start(game)
    with pytest.raises(ValueError):
        game.advance(state["session_id"], step)
    assert game.state(state["session_id"]) == state


def test_early_exit_is_visible_but_loss_and_full_horizon_targets_wait(tmp_path):
    game = _fixture(tmp_path)
    state = _start(game)
    sid = state["session_id"]
    state = game.advance(sid, 20)
    assert state["position"]["status"] == "CLOSED"
    assert state["position"]["realized_R"] == pytest.approx(1.2)
    assert state["feedback"]["first_event"] == {"event": "TAKE", "seconds": 20.}
    for key in ("outcome", "lab", "heads", "temporal_audit"):
        assert state[key] is None
    assert state["comparison"] == []
    with pytest.raises(ValueError):
        game.loss(sid, P)
    state = game.advance(sid, 279.999999)
    assert state["outcome"] is None
    assert game.receipt(sid)["outcome"] is None
    state = game.advance(sid, .000001)
    assert state["cursor_seconds"] == 300
    assert state["outcome"]["state_index"] == 0
    assert state["lab"]["gradient_check"]["passed"]
    assert len(state["comparison"]) == 4


def test_stopped_equity_and_post_exit_shadow_really_differ(tmp_path):
    game = _fixture(tmp_path)
    state = _start(game, "continuation_2r")
    state = game.advance(state["session_id"], 300)
    assert state["outcome"]["state_index"] == 3
    assert state["outcome"]["clean_reward_R"] == pytest.approx(-1.4)
    assert state["outcome"]["terminal_R"] == pytest.approx(2.2)
    assert state["position"]["equity_path"][-1]["value"] == pytest.approx(-1.4)
    assert state["position"]["shadow_path"][-1]["value"] == pytest.approx(2.2)
    # This full-H description can be retained after a stopped-out action.
    assert state["outcome"]["retention_state_index"] == 4


def test_economic_exit_publication_after_horizon_is_withheld(tmp_path):
    game = _fixture(tmp_path, quotes=_quotes("flat"))
    state = _start(game)
    sid = state["session_id"]
    state = game.advance(sid, 300)
    assert state["outcome"]["state_index"] == 6
    assert state["outcome"]["clean_reward_R"] == 0
    assert state["outcome"]["economic_status"] == "PENDING"
    assert state["outcome"]["economic_reward_R"] is None
    assert state["heads"]["economic"]["loss"] is None
    assert all(c["economic_reward_R"] is None for c in state["comparison"])
    state = game.advance(sid, 1)
    assert state["outcome"]["economic_status"] == "COMPLETE"
    assert state["outcome"]["economic_release_seconds"] == 301
    assert state["outcome"]["economic_reward_R"] == pytest.approx(-.4)
    assert state["heads"]["economic"]["loss"] is not None


@pytest.mark.parametrize("failure", ["invalid", "locked", "epoch", "gap", "stale"])
def test_observed_support_failure_cannot_reopen_unknown_action(tmp_path, failure):
    quotes = _quotes("flat")
    at_failure = quotes.available_ns == ORIGIN + 100 * NS
    if failure == "invalid":
        quotes.loc[at_failure, "valid"] = False
    elif failure == "locked":
        quotes.loc[at_failure, "ask_nano"] = quotes.loc[at_failure, "bid_nano"]
    elif failure == "epoch":
        quotes.loc[quotes.available_ns >= ORIGIN + 100 * NS, "epoch"] = 1
    elif failure == "gap":
        quotes = quotes.loc[~quotes.available_ns.between(ORIGIN + 100 * NS, ORIGIN + 131 * NS)].copy()
    else:
        quotes = quotes.loc[quotes.available_ns < ORIGIN + 100 * NS].copy()
    game = _fixture(tmp_path, quotes=quotes)
    state = _start(game)
    state = game.advance(state["session_id"], 140)
    assert state["position"]["status"] == "UNKNOWN"
    assert state["position"]["mark_R"] is None
    if failure != "stale":
        assert any(p["value"] is None for p in state["position"]["shadow_path"])


def test_future_economic_support_failure_is_not_disclosed_at_clean_horizon(tmp_path):
    quotes = _quotes("flat")
    quotes.loc[quotes.available_ns == ORIGIN + 301 * NS, "valid"] = False
    game = _fixture(tmp_path, quotes=quotes)
    state = _start(game)
    sid = state["session_id"]
    state = game.advance(sid, 300)
    assert state["outcome"]["state_index"] == 6
    assert state["outcome"]["economic_status"] == "PENDING"
    assert state["outcome"]["economic_reward_R"] is None
    assert state["heads"]["economic"]["gradient"] is None
    state = game.advance(sid, 3)
    assert state["outcome"]["economic_status"] == "CENSORED"
    assert state["outcome"]["economic_reward_R"] is None
    assert state["heads"]["economic"]["gradient"] is None


def test_wait_is_a_recorded_decision_and_not_a_fabricated_training_trade(tmp_path):
    game = _fixture(tmp_path)
    state = game.start("scene_01")
    sid = state["session_id"]
    state = game.action(sid, "wait")
    assert state["decision"]["action_id"] == "WAIT"
    state = game.advance(sid, 300)
    assert state["position"] is None
    assert state["outcome"] is None
    assert state["lab"] is None
    assert len(state["comparison"]) == 4
    with pytest.raises(ValueError):
        game.loss(sid, P)


def test_attempt_journal_survives_reset_and_server_restart(tmp_path):
    game = _fixture(tmp_path)
    first = _start(game)
    game.advance(first["session_id"], 10)
    second = game.reset(first["session_id"])
    assert second["attempt"] == 2 and second["repeated"]
    assert second["session_id"] != first["session_id"]
    assert game.state(first["session_id"])["cursor_seconds"] == 10
    reloaded = ReplayGame(tmp_path)
    third = reloaded.start("scene_01")
    assert third["attempt"] == 3 and third["repeated"]
    events = [json.loads(line) for line in game.journal.read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in events] == ["start", "decision", "advance", "start", "start"]
    assert events[1]["feature_digest"] == first["past"]["feature_digest"]
    assert events[1]["cursor_seconds"] == 0


def test_packet_digest_detects_teacher_or_tape_tampering(tmp_path):
    game = _fixture(tmp_path)
    path = tmp_path / "scene_01.json"
    packet = json.loads(path.read_text(encoding="utf-8"))
    packet["targets"][0]["clean_reward_R"] = 999
    write_json(path, packet)
    with pytest.raises(ValueError):
        game.start("scene_01")


@pytest.fixture
def http_game(tmp_path):
    game = _fixture(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(game))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield game, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _http(url, data=None, origin=None):
    headers = {"Content-Type": "application/json"}
    if origin is not None:
        headers["Origin"] = origin
    body = None if data is None else json.dumps(data).encode()
    request = Request(url, data=body, headers=headers)
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as response:
        return response.code, dict(response.headers), response.read()
    with response:
        return response.status, dict(response.headers), response.read()


def test_http_serves_only_allowlisted_assets_and_no_private_replay_files(http_game):
    _, url = http_game
    code, headers, body = _http(url + "/api/scenes")
    assert code == 200 and json.loads(body)["scenes"][0]["id"] == "scene_01"
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    code, _, body = _http(url + "/")
    assert code == 200 and b"<!doctype html" in body.lower()
    for path in ("/scene_01.json", "/scene_01.parquet", "/manifest.json", "/attempts.jsonl",
                 "/game.py", "/../game.py", "/%2e%2e/game.py", "/static/../scene_01.json"):
        assert _http(url + path)[0] == 404


def test_http_enforces_replay_gates_and_origin(http_game):
    _, url = http_game
    assert _http(url + "/api/session", {"scene_id": "scene_01"}, "https://unrelated.invalid")[0] == 403
    code, _, body = _http(url + "/api/session", {"scene_id": "scene_01"}, url)
    assert code == 200
    sid = json.loads(body)["session_id"]
    assert _http(url + "/api/advance", {"session_id": sid, "seconds": 1}, url)[0] == 400
    assert _http(url + "/api/loss", {"session_id": sid, "probabilities": P}, url)[0] == 400
    code, _, body = _http(url + "/api/action", {"session_id": sid, "mode": "direct", "side": -1, "take_R": 2}, url)
    assert code == 200 and json.loads(body)["decision"]["physical_side"] == -1
    code, _, body = _http(url + "/api/receipt?session_id=" + sid)
    assert code == 200 and json.loads(body)["outcome"] is None
    assert _http(url + "/api/session", {"scene_id": "../../private"}, url)[0] == 400
