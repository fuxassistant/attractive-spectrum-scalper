"""Validate the extracted archive, rebuild raw observation prefixes, then disclose outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rebuild_example import one_position, rebuild
from score import contextual_decisions, score, settle


HERE = Path(__file__).resolve().parent


def match_inputs(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=True)


def verify_integrity():
    values = json.loads((HERE / "checksums.json").read_text())
    for name, expected in values.items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return len(values)


def test_publication_order():
    ns = 10**9
    c = pd.DataFrame(dict(origin_id=[1,2,3,4,5], signal_ns=np.array([0,50,50,951,952])*ns))
    pubs = pd.DataFrame(dict(origin_id=[1,5], closed_ns=np.array([50,1000])*ns))
    chosen = one_position(c, pubs, np.zeros(len(c)), np.ones(len(c), dtype=bool))
    np.testing.assert_array_equal(chosen, [True,True,False,True,False])
    # Original ID 2 has no closure. It blocks the tied ID 3 and releases by ID 4 at 50+901 sec.
    np.testing.assert_array_equal(chosen, one_position(c, pubs.iloc[:1], np.zeros(len(c)), np.ones(len(c), dtype=bool)))


def verify(prefixes):
    paths = verify_integrity()
    sample = pd.read_parquet(HERE / "example_inputs.parquet")
    schema = json.loads((HERE / "schema.json").read_text())
    assert len(schema["break_features"]) == 205 and len(schema["race_features"]) == 66
    assert set(schema["race_features"][:-1]).issubset(schema["break_features"])
    assert set(["flip_ns","exit_ns","closed_ns","follow","short","long","k","race_class","external"]).isdisjoint(sample)
    actual, pubs, raw_count = rebuild()
    match_inputs(actual, sample)
    settlements = pd.read_parquet(HERE / "example_settlements.parquet")
    match_inputs(pubs, settlements)
    scores = score(actual)
    decision = settle(scores, pubs).set_index("origin_id")
    ref = pd.read_parquet(HERE / "reference/archived_scores.parquet").set_index("origin_id")
    decision = decision.loc[ref.index]
    forecasts = ["p_break","p_reach","p_follow"]+[f"p_tree_{i}" for i in range(6)]
    diff = float(np.max(np.abs(decision[forecasts].to_numpy()-ref[forecasts].to_numpy())))
    assert diff < 2e-13
    for col in ["action","asked","accepted"]:
        np.testing.assert_array_equal(decision[col], ref[col])
    np.testing.assert_allclose(decision.known_cash, ref.known_cash, equal_nan=True, atol=1e-9)
    human = pd.read_csv(HERE / "reference/decisions.csv").set_index("origin_id").loc[decision.index]
    for col in ["action","asked","accepted","shadow_count"]:
        np.testing.assert_array_equal(decision[col], human[col])
    np.testing.assert_allclose(decision.p_follow, human.p_follow, atol=1e-15)
    snap = json.loads((HERE / "snapshot.json").read_text())
    assert snap["latest_prior_outcome_maturity_ns"] < sample.signal_ns.min()
    assert snap["known"] == decision.known_cash.count() and np.isclose(snap["net"], decision.known_cash.sum())
    assert raw_count == 249 and len(actual) == 247 and len(pubs) == 245
    history = pd.read_parquet(HERE / "shadow_history.parquet")
    assert len(history) == 132 and history.week.nunique() == 8 and history.closed_ns.max() < actual.signal_ns.min()
    veto = pd.read_parquet(HERE / "reference/veto_examples.parquet")
    older = pd.read_parquet(HERE / "reference/veto_history.parquet")
    original, _, _ = contextual_decisions(veto.drop(columns="asked"), older)
    np.testing.assert_array_equal(original, veto.asked)
    assert len(veto) == 13 and np.sum(original == 0) == 2
    test_publication_order()
    audits = []
    if prefixes:
        points = np.unique(np.r_[actual.signal_ns.iloc[[4,80,100,200]].to_numpy(),
                                 scores.loc[scores.action.ne(0), "signal_ns"].iloc[[0,-1]].to_numpy()])
        for cutoff in points:
            shortened, closed, _ = rebuild(cutoff=int(cutoff))
            wanted = actual[actual.signal_ns <= cutoff].copy()
            match_inputs(shortened, wanted)
            # Some physically unchanged BBO rows are compacted; every event still available on this prefix
            # must agree with the full tape. Strategy actions and acceptance must agree exactly.
            assert (closed.closed_ns <= cutoff).all()
            past = pubs[pubs.closed_ns <= cutoff].copy()
            match_inputs(closed, past)
            prefix_score = settle(score(shortened), closed).set_index("origin_id")
            expected = decision.loc[prefix_score.index]
            np.testing.assert_array_equal(prefix_score.asked, expected.asked)
            np.testing.assert_array_equal(prefix_score.accepted, expected.accepted)
            np.testing.assert_allclose(prefix_score[forecasts], expected[forecasts], atol=2e-13)
            audits.append(dict(cutoff_ns=int(cutoff), slots=len(shortened), settlements=len(closed)))
    return dict(files_verified=paths, native_opportunities=raw_count, mechanical_slots=len(actual),
        columns_per_slot=205, native_known_settlements=len(pubs), max_probability_difference=diff,
        requests=int(decision.asked.ne(0).sum()), admitted=int(decision.accepted.sum()),
        known_cash=int(decision.known_cash.count()), net_usd_per_oz=round(float(decision.known_cash.sum()), 6),
        older_real_gate_examples=len(veto), older_vetoes=int(np.sum(original == 0)), prefixes=audits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", action="store_true", help="Also rebuild six incomplete physical tapes")
    args = parser.parse_args()
    print(json.dumps(verify(args.prefixes), indent=2))
