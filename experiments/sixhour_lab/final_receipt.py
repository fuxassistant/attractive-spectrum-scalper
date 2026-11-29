"""Freeze the small research checkpoints and validate the published evidence against the local files."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "research_results/sixhour_lab"
LEGACY = LAB / "legacy"
PACK = LAB / "frozen_models"
MODELS = {
    "seed31_oneway0.1": "shared",
    "seed31_oneway0.225": "shared",
    "delayedfeed_seed31_oneway0.225": "delayedfeed",
    "delayedfeed_seed73_oneway0.225": "delayedfeed",
    "feecontext_seed31_oneway0.225": "feecontext",
    "feecontext_seed73_oneway0.225": "feecontext",
    "feecapcontrol_seed31_oneway0.225": "feecontext",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    import torch
    import numpy as np
    from .legacy_gc import upstream

    source = json.loads((LEGACY / "source.json").read_text())
    scratch = Path(source["scratch"])
    PACK.mkdir(parents=True, exist_ok=True)
    checkpoints = {}
    for name, family in MODELS.items():
        folder = scratch / name
        weeks = pd.read_csv(LEGACY / name / "weekly_results.csv").query("policy=='enriched_adaptive'")
        last = weeks.sort_values("start_ms").iloc[-1]
        assert len(weeks) == 89
        target = PACK / name
        target.mkdir(exist_ok=True)
        files = {
            "adaptive.pt": folder / "weeks" / last.week / "adaptive.pt",
            "run_contract.json": folder / "run_contract.json",
            "normalizer.json": folder / "normalizer.json",
            "schema.json": scratch / family / "cache/manifest.json",
        }
        hashes = {}
        for label, original in files.items():
            output = target / label
            if not output.exists() or sha(output) != sha(original):
                shutil.copyfile(original, output)
            hashes[label] = sha(output)
            assert hashes[label] == sha(original)
        state = torch.load(target / "adaptive.pt", weights_only=True, map_location="cpu")
        assert state and all(torch.isfinite(value).all().item() for value in state.values())
        schema = json.loads((target / "schema.json").read_text())
        norm = json.loads((target / "normalizer.json").read_text())
        features = len(schema["feature_names"])
        assert features == len(norm["mean"]) == len(norm["std"])
        data = upstream(name)
        from poi_strategy.learner import ActionValue, embeddings, head_arrays
        fields = schema["feature_names"]
        model = ActionValue(fields, range(features), schema["ordered_visit_features"],
                            np.asarray(norm["mean"], dtype=np.float32), np.asarray(norm["std"], dtype=np.float32))
        model.load_state_dict(state)
        model.eval()
        ids = np.flatnonzero((data.time >= last.start_ms) & data.train_candidate & data.valid)[:3]
        assert len(ids)==3
        embedding = embeddings(model,data,ids)
        w1,b1,w2,b2 = head_arrays(model)
        inputs = np.zeros((3,68))
        inputs[:,:64] = embedding
        inputs[:,65] = 1.  # Flat portfolio, initial capital.
        q = np.maximum(inputs@w1.T+b1,0.)@w2.T+b2
        assert q.shape==(3,3) and np.isfinite(q).all()
        checkpoints[name] = dict(week=last.week, cutoff_ms=int(last.start_ms), hashes=hashes,
                                  features=features,tensors=len(state),reloaded_decisions=data.time[ids].tolist(),
                                  reloaded_flat_q=q.tolist())
    (PACK / "manifest.json").write_text(json.dumps(checkpoints, indent=2))
    return checkpoints


def audit_links():
    documents = [ROOT / "experiments/sixhour_lab/REPORT_RU.md", ROOT / "experiments/sixhour_lab/FORWARD_RU.md",
                 ROOT / "experiments/sixhour_lab/FOUR_WEEKS_RU.md",
                 LAB / "REPORT_RU.md", LEGACY / "REPORT_RU.md", LEGACY / "LEARNING_RU.md",
                 LEGACY / "phase_range_transfer/REPORT_RU.md", LAB / "return_budget/REPORT_RU.md",
                 LAB / "fifo_first_fill/REPORT_RU.md", LAB.parent / "sixhour_sequence/POI_RANGE_PHASE_RU.md"]
    checked = {}
    for doc in documents:
        targets = re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', doc.read_text(encoding="utf-8"))
        local = [unquote(value.strip("<>").split("#", 1)[0]) for value in targets
                 if not value.startswith(("http:", "https:", "#"))]
        for rel in local:
            assert (doc.parent / rel).is_file(), (doc, rel)
        checked[doc.relative_to(ROOT).as_posix()] = len(local)
    return checked


def verify():
    old = pd.read_csv(LEGACY / "seed31_oneway0.1/weekly_results.csv").query("policy=='enriched_adaptive'")
    old_profit = old.net_pnl.sum()
    assert abs(old_profit-2606.14)<1e-6
    gate = pd.read_csv(LEGACY / "seed31_oneway0.225/turnover_scores.csv")
    gate = gate[(gate.split=="all")&(gate.arm=="all_1")&(gate.fee==.225)].iloc[0]
    assert abs(gate.total-1636.815)<1e-6 and round(gate.full_week_median,2)==10.13
    cutoff = pd.read_csv(LEGACY / "weekly_causality.csv")
    assert len(cutoff) == 89
    for field in ["cash_known_max_ms", "bootstrap_state_max_ms", "route_known_max_ms"]:
        assert (cutoff[field] < cutoff.cutoff_ms).all(), field
    prefixes = json.loads((LEGACY / "boundary_prefixes.json").read_text())
    assert not any(row["mismatch_rows"] for row in prefixes)
    forecasts = pd.read_parquet(LEGACY / "regime_forecast/predictions.parquet")
    assert (forecasts.latest_training_week < forecasts.week).all()
    costs = pd.read_csv(LEGACY / "gc_transfer/action_friction/maturity.csv")
    assert (costs.latest_maturity < costs.cutoff).all() and (costs.cutoff <= costs.first_usable).all()
    phase = pd.read_parquet(LEGACY / "phase_range_transfer/scenario_predictions.parquet")
    assert (phase.last_mature_ms < phase.signal_ms).all()
    local = pd.read_parquet(LEGACY / "phase_range_transfer/london_ny_cases.parquet")
    assert (local.london_mature < local.signal_ms).all()
    returns = pd.read_parquet(LAB / "return_budget/forecasts.parquet")
    assert (returns.train_latest < returns.signal_cutoff).all() and (returns.signal_cutoff <= returns.signal).all()
    surface = pd.read_csv(LAB / "return_budget/surface.csv")
    native_summer = surface.query("period=='test' and bank=='clock'")
    unbounded = native_summer.sort_values(["minutes", "adverse"]).iloc[-1]
    assert unbounded.known_path == 905 and unbounded.successes == 804
    controls = pd.read_csv(LAB / "return_budget/matched_admission.csv")
    assert len(controls) == 8 and controls.draws.eq(512).all()
    inventory = {}
    for label in ["", "wait_3s", "wait_30s", "wait_120s", "brick_1", "brick_2"]:
        fills = pd.read_parquet(LAB / "fifo_first_fill" / label / "states.parquet")
        assert len(fills)==558 and (fills.loc[fills.active,"latest_training_ns"]<fills.loc[fills.active,"decision"]).all()
        inventory[label or "first_fill"] = int(fills.active.sum())
    phase_fifo = json.loads((LAB.parent/"sixhour_sequence/poi_range_phase_verification.json").read_text())
    assert phase_fifo["standalone_daily_cash_and_reservations_verified_each"] == 113
    shared = pd.read_csv(LAB.parent/"sixhour_sequence/poi_range_phase_accounts.csv").query("split=='all' and policy=='first'").iloc[0]
    assert shared.phase_entries+shared.pair_first==shared.real_entries==548 and shared.days_with_two_or_more==109
    checks=json.loads((LAB/"fifo_first_fill/quote_spotcheck.json").read_text())
    assert checks["checks"]==12 and checks["direct_quote_cash_mismatches"]==0
    native = json.loads((LAB.parent / "sixhour_flow/canonical/peer_phase/hybrid_native_receipt.json").read_text())
    assert native["mismatches"] == 0 and native["unique"] == 1771
    suites = {}
    for name in ("repository_final", "research_final"):
        path = LAB / (name + ".xml")
        tree = ElementTree.parse(path).getroot()
        records = tree.findall("testsuite") if tree.tag == "testsuites" else [tree]
        counts = {field: sum(int(v.attrib.get(field, 0)) for v in records)
                  for field in ("tests", "failures", "errors", "skipped")}
        assert counts["tests"] and not counts["failures"] and not counts["errors"]
        suites[name] = counts
    outputs = [LAB / "legacy/weekly_calendar.png", LEGACY / "phase_range_transfer/phase_eras.png",
               LEGACY / "regime_forecast/forecast_weeks.png", LAB / "return_budget/return_time_risk.png",
               PACK / "manifest.json", LAB / "repository_final.xml", LAB / "research_final.xml"]
    receipt = dict(weekly_causal_decisions=int(cutoff.decisions.sum()), archived_weeks=len(cutoff),
                   boundary_comparisons=len(prefixes), walk_forward_probabilities=len(forecasts),
                   session_shadow_predictions=len(phase), new_york_policy_rows=len(local),
                   native_cost_cutoffs=len(costs), capped_return_scores=len(returns),
                   native_campaigns_checked=native["unique"], fifo_decision_views=inventory,
                   single_slot_sources_verified=113, quote_spot_checks=checks["checks"], historical_gru_cash=old_profit,
                   hybrid_active_days=int(shared.days_with_two_or_more), docs=audit_links(), tests=suites,
                   hashes={f.relative_to(ROOT).as_posix():sha(f) for f in outputs})
    (LAB / "final_audit.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print("model families", len(freeze()))
    else:
        print(json.dumps(verify(), indent=2))
