"""Independent prefix, decision, maturity and observer HTTP boundary checks."""
from contextlib import contextmanager
import copy
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading

import numpy as np
import pandas as pd
import pytest

from experiments.poi_interaction_v1.game import POIGame
from experiments.poi_interaction_v1.server import handler
from experiments.poi_interaction_v1.targets import NS, TICK


ORIGIN = 1_787_040_000 * NS
CONFIG = dict(horizon_seconds=300, bin_ticks=10, far_ticks=10,
              far_confirmation_seconds=3, accept_seconds=10,
              max_quote_age_seconds=30, residual_ticks=10,
              scene_history_seconds=2700)


def make_game(tmp_path, kind="pass", *, poisoned=False, coverage_seconds=300):
    data = tmp_path / (kind + ("_poison" if poisoned else ""))
    (data / "scenes").mkdir(parents=True)
    times = [-20, -10, -5, 0]
    prices = [100.5, 98.8, 99.7, 100.5]
    if kind == "same_ns":
        times += [0, 1] + list(range(10, 301, 10))
        prices += [102.] * (len(times) - len(prices))
    elif kind == "none":
        times += [1] + list(range(10, 301, 10))
        prices += [101.1] * (len(times) - len(prices))
    else:
        times += [1, 5, 6] + list(range(10, 301, 10))
        prices += [102.] * (len(times) - len(prices))
    bids = np.rint(np.asarray(prices) * NS).astype(np.int64)
    q = pd.DataFrame(dict(available_ns=ORIGIN + np.asarray(times, dtype=np.int64) * NS,
                         bid_nano=bids, ask_nano=bids + TICK,
                         valid=np.ones(len(times), dtype=bool),
                         epoch=np.ones(len(times), dtype=np.int64),
                         source_ordinal=np.arange(len(times), dtype=np.int64)))
    if kind == "gap":
        q.loc[q.available_ns == ORIGIN + 6 * NS, "valid"] = False
    if poisoned:
        q.loc[4:, "bid_nano"] = 1000 * NS
        q.loc[4:, "ask_nano"] = 1000 * NS + TICK
        q.loc[4:, "valid"] = False
    past = dict(t_ns=ORIGIN, source_ordinal=3, zone_low_nano=100 * NS,
                zone_high_nano=101 * NS, approach_side=-1, poi_id="known-place",
                poi_available_ns=ORIGIN-20*NS, previous_arrival_ns=ORIGIN-20*NS,
                previous_departure_ns=ORIGIN-8*NS,
                previous_departure_price_nano=98_800_000_000,
                approach_start_ns=ORIGIN-5*NS, prior_visits=1,
                absence_seconds=8., previous_dwell_seconds=10.)
    packet = dict(past=past, origin_local_index=3,
                  coverage_end_ns=ORIGIN + coverage_seconds * NS,
                  selection="Fixed synthetic identity, no outcome filtering",
                  synthetic=True,
                  private_future={"secret": "MUST_NOT_APPEAR_IN_BLIND_PAYLOAD", "target": "PASS"})
    (data / "catalog.json").write_text(json.dumps(dict(protocol=CONFIG, scenes=[
        dict(id="example", title="Known contact", date="2026-08-18")
    ])), encoding="utf-8")
    (data / "scenes" / "example.json").write_text(json.dumps(packet), encoding="utf-8")
    q.to_parquet(data / "scenes" / "example.parquet", index=False)
    (data / "private_future.json").write_text('{"secret":true}', encoding="utf-8")
    return POIGame(data), q


def without_session(state):
    value = copy.deepcopy(state)
    value.pop("session_id")
    return value


def start_and_choose(game, choice="WAIT", mode="direct"):
    state = game.start("example")
    return game.action(state["session_id"], mode, choice)


def test_initial_origin_excludes_later_same_timestamp_ordinal(tmp_path):
    game, _ = make_game(tmp_path, "same_ns")
    initial = game.start("example")
    assert initial["quotes"][-1] == [0., 100.5]
    assert max(price for _, price in initial["quotes"] if price is not None) == 100.5
    assert initial["feedback"]["first_event"] is None
    assert initial["feedback"]["residual"] is None
    assert initial["feedback"]["full_horizon"] is None
    assert initial["origin_ordinal"] == "3"
    game.action(initial["session_id"], "direct", "LONG")
    revealed = game.advance(initial["session_id"], 0.000000001)
    assert revealed["quotes"][-1] == [0., 102.]
    assert revealed["feedback"]["residual"]["event"] == "UP"
    assert revealed["feedback"]["residual"]["confirm_seconds"] == 0.
    assert revealed["origin_bid"] == initial["origin_bid"] == 100.5


def test_entire_blind_payload_is_invariant_to_poisoned_future(tmp_path):
    clean, _ = make_game(tmp_path, "same_ns")
    poison, _ = make_game(tmp_path, "same_ns", poisoned=True)
    before = without_session(clean.start("example"))
    after = without_session(poison.start("example"))
    assert before == after
    serialized = json.dumps(before)
    assert "MUST_NOT_APPEAR_IN_BLIND_PAYLOAD" not in serialized
    assert "private_future" not in serialized
    assert "first_training_label" not in serialized


def test_each_reveal_contains_only_prefix_and_receipt_has_no_private_future(tmp_path):
    game, _ = make_game(tmp_path)
    state = start_and_choose(game)
    sid = state["session_id"]
    for step in (.5, .5, 2., 1.):
        state = game.advance(sid, step)
        assert all(t <= state["cursor_seconds"] for t, _ in state["quotes"])
        assert state["feedback"]["full_horizon"] is None
    receipt = game.receipt(sid)
    assert receipt["state"] == state
    assert "MUST_NOT_APPEAR_IN_BLIND_PAYLOAD" not in json.dumps(receipt)
    assert [x["type"] for x in receipt["actions"]] == ["choice"] + ["advance"] * 4


def test_choice_frozen_and_no_reveal_without_choice(tmp_path):
    game, _ = make_game(tmp_path)
    state = game.start("example")
    sid = state["session_id"]
    with pytest.raises(ValueError, match="Сначала"):
        game.advance(sid, 1)
    with pytest.raises(ValueError, match="Неизвестный"):
        game.action(sid, "semantic", "BUY")
    picked = game.action(sid, "semantic", "REJECT")
    assert picked["decision"] == {"mode": "semantic", "choice": "REJECT"}
    with pytest.raises(ValueError, match="один раз"):
        game.action(sid, "direct", "LONG")
    game.advance(sid, 1)
    with pytest.raises(ValueError, match="один раз"):
        game.action(sid, "semantic", "PASS")
    assert game.receipt(sid)["state"]["decision"] == picked["decision"]


@pytest.mark.parametrize("step", [0, -1, True, float("nan"), float("inf"), "1"])
def test_non_forward_or_invalid_steps_are_rejected(tmp_path, step):
    game, _ = make_game(tmp_path)
    state = start_and_choose(game)
    with pytest.raises(ValueError):
        game.advance(state["session_id"], step)


def test_early_fact_does_not_release_training_loss_before_maturity(tmp_path):
    game, _ = make_game(tmp_path)
    state = start_and_choose(game)
    sid = state["session_id"]
    early = game.advance(sid, 5)
    assert early["feedback"]["first_event"]["event"] == "PASS"
    assert early["feedback"]["first_event"]["confirm_seconds"] == 4
    assert early["feedback"]["full_horizon"] is None
    assert not game.loss(sid, [0, 0, 0, 0])["available"]
    mature = game.advance(sid, 295)
    assert mature["feedback"]["full_horizon"]["label"] == "PASS"
    assert game.loss(sid, [0, 0, 0, 0])["available"]


def test_early_fact_survives_gap_but_unknown_suppresses_loss(tmp_path):
    game, _ = make_game(tmp_path, "gap")
    state = start_and_choose(game)
    sid = state["session_id"]
    early = game.advance(sid, 5)
    assert early["feedback"]["first_event"]["event"] == "PASS"
    final = game.advance(sid, 295)
    assert final["feedback"]["first_event"]["event"] == "PASS"
    assert final["feedback"]["full_horizon"] == dict(known=False, label="UNKNOWN", censor_seconds=6.)
    assert final["feedback"]["current_state"] == "ABOVE"
    unavailable = game.loss(sid, [0, 0, 0, 0])
    assert not unavailable["available"]
    assert unavailable["training_label"] == "UNKNOWN"
    assert "gradient" not in unavailable


@pytest.mark.parametrize("break_kind", ["invalid", "epoch", "age"])
def test_recovered_quote_restarts_current_dwell_but_never_repairs_target(tmp_path, break_kind):
    game, q = make_game(tmp_path)
    q.loc[4:, "bid_nano"] = 100_500_000_000
    q.loc[4:, "ask_nano"] = 100_600_000_000
    if break_kind == "invalid":
        q.loc[q.available_ns == ORIGIN + 6 * NS, "valid"] = False
        expected = 290.
    elif break_kind == "epoch":
        q.loc[q.available_ns >= ORIGIN + 10 * NS, "epoch"] = 2
        expected = 290.
    else:
        q = q.loc[~q.available_ns.between(ORIGIN + 10*NS, ORIGIN + 30*NS)]
        expected = 260.
    q.to_parquet(game.data / "scenes" / "example.parquet", index=False)
    state = start_and_choose(game)
    final = game.advance(state["session_id"], 300)
    assert final["feedback"]["current_state"] == "INSIDE"
    assert final["feedback"]["elapsed_inside_seconds"] == expected
    assert final["feedback"]["full_horizon"]["label"] == "UNKNOWN"
    assert not game.loss(state["session_id"], [0, 0, 0, 0])["available"]


def test_declared_source_frontier_caps_visible_quotes_and_training(tmp_path):
    game, _ = make_game(tmp_path, coverage_seconds=5)
    state = start_and_choose(game)
    final = game.advance(state["session_id"], 300)
    assert all(t <= 5 for t, _ in final["quotes"])
    assert final["feedback"]["first_event"]["event"] == "PASS"
    assert final["feedback"]["full_horizon"]["label"] == "UNKNOWN"
    assert not game.loss(state["session_id"], [0, 0, 0, 0])["available"]


def test_mature_none_can_be_displayed_without_an_event_onset(tmp_path):
    game, _ = make_game(tmp_path, "none")
    state = start_and_choose(game)
    final = game.advance(state["session_id"], 300)
    assert final["finished"]
    assert final["feedback"]["first_event"]["event"] == "NONE"
    assert final["feedback"]["first_event"]["confirm_seconds"] == 300
    assert final["feedback"]["full_horizon"]["label"] == "NONE"
    loss = game.loss(state["session_id"], [0, 0, 0, 0])
    assert loss["training_label"] == "NONE"
    assert loss["gradient"] == [.25, .25, .25, -.75]


def test_manual_loss_gradient_finite_differences_shift_and_small_step(tmp_path):
    game, _ = make_game(tmp_path)
    state = start_and_choose(game)
    sid = state["session_id"]
    game.advance(sid, 300)
    logits = np.array([-.7, .2, 1.3, -.1])
    baseline = game.loss(sid, logits.tolist())
    assert baseline["labels"] == ["REJECT", "PASS", "ACCEPT_IN", "NONE"]
    assert sum(baseline["probabilities"]) == pytest.approx(1)
    assert sum(baseline["gradient"]) == pytest.approx(0, abs=1e-15)
    for i in range(4):
        eps = np.zeros(4)
        eps[i] = 1e-6
        numerical = (game.loss(sid, (logits+eps).tolist())["loss"] -
                     game.loss(sid, (logits-eps).tolist())["loss"]) / 2e-6
        assert baseline["gradient"][i] == pytest.approx(numerical, abs=2e-10)
    shifted = game.loss(sid, (logits+7).tolist())
    assert shifted["loss"] == pytest.approx(baseline["loss"], abs=1e-14)
    assert shifted["gradient"] == pytest.approx(baseline["gradient"], abs=1e-14)
    step = game.loss(sid, (logits-.5*np.array(baseline["gradient"])).tolist())
    assert step["loss"] < baseline["loss"]


@contextmanager
def live_server(game):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(game))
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
        body = None
        if data is not None:
            body = json.dumps(data)
            headers["Content-Type"] = "application/json"
        if origin is not None:
            headers["Origin"] = origin
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_http_allowlist_keeps_private_future_unserved_and_blocks_cross_origin(tmp_path):
    game, _ = make_game(tmp_path)
    with live_server(game) as address:
        status, headers, body = request(address, "GET", "/api/scenes")
        assert status == 200
        assert json.loads(body)["scenes"][0]["id"] == "example"
        assert headers["Cache-Control"] == "no-store"
        assert headers["X-Content-Type-Options"] == "nosniff"
        for path in ("/scenes/example.json", "/scenes/example.parquet", "/catalog.json",
                     "/private_future.json", "/../scenes/example.json", "/static/../config.json"):
            assert request(address, "GET", path)[0] == 404
        status, _, _ = request(address, "POST", "/api/session", {"scene_id": "example"},
                               origin="https://unrelated.example")
        assert status == 403
        assert game.sessions == {}
        own_origin = "http://%s:%s" % address
        status, _, body = request(address, "POST", "/api/session", {"scene_id": "example"},
                                  origin=own_origin)
        assert status == 200
        state = json.loads(body)
        assert state["feedback"]["full_horizon"] is None
        assert "MUST_NOT_APPEAR_IN_BLIND_PAYLOAD" not in body.decode()
