"""Freeze an integrated player, seal entries, seal post-fill protection, and only then evaluate a single account."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256, write_json
from . import account, execution


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def prepare_dates(root):
    root.mkdir(parents=True, exist_ok=True)
    dates = {k: sorted(v) for k, v in account.cohort_dates().items()}
    dest = root / "test_dates.json"
    if dest.exists() and read(dest) != dates:
        raise ValueError("Test calendar already exists and differs")
    if not dest.exists():
        write_json(dest, dates)


def freeze(root):
    dest = root / "freeze.json"
    if dest.exists():
        raise FileExistsError(dest)
    prepare_dates(root)
    required = [root/"learner_dev_v1"/"model.joblib", root/"learner_dev_v1"/"fit_receipt.json",
                root/"events_dev_v1"/"complete.json", root/"execution_dev_v1"/"complete.json",
                root/"late_clock_grid.json", root/"date_inventory.json", root/"test_dates.json"]
    sources = ["protocol.json", "events.py", "external_events.py", "late_cache.py", "account.py", "execution.py", "learner.py", "runner.py"]
    inputs = {str(p.relative_to(root)): sha256(p) for p in required}
    code = {s: sha256(HERE/s) for s in sources}
    write_json(dest, dict(status="FROZEN_BEFORE_TEST", time_utc=stamp(), code=code, inputs=inputs,
               primary_dates=read(required[-1])["primary"], checks="One frozen actor for both 2026 cohorts and late-cache replay. "
               "Late cache bounds are the published raw timestamps. Admit complete scheduled clock range, retain internal gaps."))


def guard(root):
    frozen = read(root/"freeze.json")
    for s, expected in frozen["code"].items():
        if sha256(HERE/s) != expected:
            raise ValueError("Frozen trading code changed: " + s)
    for f, expected in frozen["inputs"].items():
        if sha256(root/f) != expected:
            raise ValueError("Frozen source changed: " + f)
    return sha256(root/"freeze.json")


def project_entries(root, source, out):
    from . import learner
    proof = guard(root)
    episodes = pd.read_parquet(source/"episodes.parquet")
    event_x = pd.read_parquet(source/"events.parquet")
    bundle = learner.load_model(root/"learner_dev_v1"/"model.joblib")
    values = learner.predict_entry(bundle, event_x)
    plans = account.choose_entries(episodes, values)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    values.to_parquet(out/"entry_values.parquet", index=False)
    plans.to_parquet(out/"entry_orders.parquet", index=False)
    write_json(out/"entry_seal.json", dict(time_utc=stamp(), freeze=proof,
               source_events=sha256(source/"events.parquet"), origins=sha256(source/"episodes.parquet"),
               orders=sha256(out/"entry_orders.parquet"), values=sha256(out/"entry_values.parquet"),
               read_for_decisions=["events.parquet", "episodes.parquet"], slots=len(plans), candidates=len(values)))


def selected_events(source, out):
    seal = read(out/"entry_seal.json")
    if sha256(out/"entry_orders.parquet") != seal["orders"] or sha256(source/"events.parquet") != seal["source_events"]:
        raise ValueError("Previously sealed entry order or source changed")
    orders = pd.read_parquet(out/"entry_orders.parquet")
    ids = np.unique(orders[["primary", "active", "positive", "mechanical"]].to_numpy())
    x = pd.read_parquet(source/"events.parquet")
    return orders, x[x.event_id.isin(ids)].copy()


def project_protection(root, source, out):
    from . import learner
    proof = guard(root)
    if (out/"action_seal.json").exists():
        raise FileExistsError(out/"action_seal.json")
    orders, chosen = selected_events(source, out)
    bars = pd.read_parquet(source/"bars.parquet")
    # Predict hypothetical post-fill decisions for every released candidate before seeing any payout.
    # The account still executes only entries already present in the previous seal.
    candidates = pd.read_parquet(source/"events.parquet")
    gate_x = execution.project_decisions(bars, candidates)
    bundle = learner.load_model(root/"learner_dev_v1"/"model.joblib")
    stops = learner.predict_stop(bundle, gate_x)
    decisions = account.choose_exits(orders, chosen, stops)
    gate_x.to_parquet(out/"gate_x.parquet", index=False)
    stops.to_parquet(out/"stop_values.parquet", index=False)
    decisions.to_parquet(out/"actions.parquet", index=False)
    write_json(out/"action_seal.json", dict(time_utc=stamp(), freeze=proof, entry_seal=sha256(out/"entry_seal.json"),
               bars=sha256(source/"bars.parquet"), gate_x=sha256(out/"gate_x.parquet"),
               directions=sha256(out/"actions.parquet"), stops=sha256(out/"stop_values.parquet"),
               logic="Project only as far as the first valid gate or terminal before that gate. No future payouts for decisions."))


def score(root, source, out, cohort):
    seal = read(out/"action_seal.json")
    if seal["freeze"] != guard(root) or seal["directions"] != sha256(out/"actions.parquet"):
        raise ValueError("Frozen actions or model differ")
    if sha256(source/"bars.parquet") != seal["bars"] or sha256(out/"entry_seal.json") != seal["entry_seal"]:
        raise ValueError("Input or order changed between sealing and scoring")
    if (out/"score").exists():
        raise FileExistsError(out/"score")
    selected_events(source, out)
    events = pd.read_parquet(source/"events.parquet")
    bars = pd.read_parquet(source/"bars.parquet")
    batch = execution.simulate_events(bars, events)
    pd.testing.assert_frame_equal(batch.decisions.reset_index(drop=True),
                                  pd.read_parquet(out/"gate_x.parquet").reset_index(drop=True))
    sealed = pd.read_parquet(out/"actions.parquet")
    book = account.score_book(sealed, batch.ledger)
    if cohort == "test":
        groups = account.cohort_dates()
        counts = book[book.role.eq("wait")].groupby("date").size()
        if set(counts.index) != groups["extended"] or not counts.eq(10).all():
            raise ValueError("Incomplete predeclared slot schedule")
    else:
        groups = {cohort: set(book.date)}
    account.analyze(book, groups, out/"score")
    batch.ledger.to_parquet(out/"score"/"event_outcomes.parquet", index=False)
    write_json(out/"scored.json", dict(time_utc=stamp(), action_seal=sha256(out/"action_seal.json"),
               score_receipt=sha256(out/"score"/"receipt.json"), event_outcomes=sha256(out/"score"/"event_outcomes.parquet")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dates", "freeze", "entries", "protection", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cohort", default="test")
    args = parser.parse_args()
    if args.stage == "dates":
        prepare_dates(args.root)
    elif args.stage == "freeze":
        freeze(args.root)
    elif args.stage == "entries":
        project_entries(args.root, args.source, args.out)
    elif args.stage == "protection":
        project_protection(args.root, args.source, args.out)
    else:
        score(args.root, args.source, args.out, args.cohort)


if __name__ == "__main__":
    main()
