"""Reproduce the recorded-market game audit and export inspectable loss figures.

This verifies the prepared scenes and the replay contract, not a trading edge.
It writes a separate audit journal and never touches the player's journal.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.opening_potential_v1.model import path_loss_grad
from experiments.opening_potential_v1.targets import ACTIONS, NS, evaluate_origin, quote_arrays
from .game import ReplayGame, encoded, sha, write_json
from .loss_lab import state_from_event


SHORT_LABELS = ["TAKE\n<=60 s", "TAKE\n60-180 s", "TAKE\n180-<300 s",
                "STOP\n<=60 s", "STOP\n60-180 s", "STOP\n180-<300 s", "TIMEOUT\n300 s"]


def _source_hashes():
    root = Path(__file__).resolve().parents[2]
    paths = list((root / "experiments/trader_replay_v1").rglob("*.py"))
    paths += [p for p in (root / "experiments/trader_replay_v1/static").glob("*")
              if p.suffix in (".js", ".css", ".html")]
    paths += list((root / "experiments/opening_potential_v1").glob("*.py"))
    paths += [root / "tests/test_trader_replay_loss.py", root / "tests/test_trader_replay_game.py"]
    return {str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in sorted(paths) if p.is_file()}


def _equal(actual, expected, field, scene):
    if actual is None or expected is None:
        okay = actual is None and expected is None
    elif isinstance(actual, (float, np.floating)) or isinstance(expected, (float, np.floating)):
        okay = bool(np.isclose(actual, expected, equal_nan=True, rtol=0., atol=1e-12))
    else:
        okay = actual == expected
    if not okay:
        raise AssertionError((scene, field, actual, expected))


def _native_equivalence(packet, quotes, scene):
    """Re-evaluate on the prepared native publications with conservative coverage."""
    past = packet["past"]
    actual = evaluate_origin(quote_arrays(quotes),
                             {"t_ns": int(past["t_ns"]), "side": int(past["side"]),
                              "amplitude": float(past["amplitude"])},
                             int(quotes.available_ns.max()) + 1)
    fields = ("clean_state_index", "clean_exit_ns", "economic_release_ns", "full_horizon_known",
              "clean_reward_R", "economic_reward_R", "terminal_R", "mfe_R", "mae_R")
    for row in actual:
        expected = next(t for t in packet["targets"] if t["action_id"] == row["action_id"])
        for field in fields:
            value = row[field]
            if isinstance(value, float) and not np.isfinite(value):
                value = None
            _equal(value, expected[field], field, scene)
    return len(actual)


def _poison_initial(game, scene, state):
    """Replace all unobserved quote values and teachers; compare exact visible JSON."""
    packet, quotes = game.cache[scene]
    changed_packet = copy.deepcopy(packet)
    for target in changed_packet["targets"]:
        target.update(clean_state_index=6, clean_reward_R=-9999., economic_reward_R=9999.,
                      terminal_R=9999., mfe_R=9999., mae_R=-9999.,
                      future_canary="UNREVEALED_TEACHER_MUST_NOT_REACH_CLIENT")
    changed_quotes = quotes.copy()
    future = changed_quotes.available_ns > int(packet["past"]["t_ns"])
    changed_quotes.loc[future, "bid_nano"] = np.where(np.arange(future.sum()) % 2, 50_000 * NS, NS)
    changed_quotes.loc[future, "ask_nano"] = changed_quotes.loc[future, "bid_nano"] + 100_000_000
    changed_quotes.loc[future, "valid"] = False
    changed_quotes.loc[future, "epoch"] = 99
    try:
        game.cache[scene] = changed_packet, changed_quotes
        poisoned_state = game.state(state["session_id"])
        if encoded(state) != encoded(poisoned_state):
            raise AssertionError(f"Future changed the initial visible state: {scene}")
    finally:
        game.cache[scene] = packet, quotes
    return {"scene_id": scene, "changed_future_quotes": int(future.sum()),
            "teachers_replaced": len(packet["targets"]), "visible_state_unchanged": True}


def _save_figure(fig, out, stem):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render_figures(representative, out):
    """Two exportable diagnostics. No derivatives through price/time are implied."""
    state = representative["state"]
    lab = state["lab"]
    if lab["status"] != "known":
        raise ValueError("The predeclared first scene/action has no known target for a diagnostic")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2, "axes.titlepad": 11})
    actual_y = lab["target"]["index"]
    title = (f'{state["scene_id"]} | {state["date"]} | continuation_1r | '
             f'actual target: {SHORT_LABELS[actual_y].replace(chr(10), " ")}')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Forecast loss and its logit gradient\n" + title, fontsize=15, y=.99)
    curve = lab["curve"]
    x = [p["logit_offset"] for p in curve]
    axes[0, 0].plot(x, [p["loss"] for p in curve], color="#2264a5", lw=2.5)
    axes[0, 0].scatter([0], [lab["loss"]], c="#c23b31", s=45, zorder=3, label="Frozen forecast")
    axes[0, 0].set(title="Smooth loss when one forecast logit changes", xlabel="Target-logit offset; other six logits fixed", ylabel="Composite path loss")
    axes[0, 0].legend()
    axes[0, 1].plot(x, [p["gradient"] for p in curve], color="#6a3d9a", lw=2.5)
    axes[0, 1].axhline(0, color="#333333", lw=.7)
    axes[0, 1].scatter([0], [lab["gradient"][actual_y]], c="#c23b31", s=45, zorder=3)
    axes[0, 1].set(title="Derivative along the same logit slice", xlabel="Target-logit offset", ylabel="dL / d target logit")
    xi = np.arange(7)
    axes[1, 0].bar(xi - .18, lab["probabilities"], .36, color="#677b8d", label="Frozen forecast")
    axes[1, 0].bar(xi + .18, lab["after_step"]["probabilities"], .36, color="#238b78", label="One revealed-example step")
    axes[1, 0].set_xticks(xi, SHORT_LABELS, fontsize=8)
    axes[1, 0].set(title=f'One local step: loss {lab["loss"]:.4f} -> {lab["after_step"]["loss"]:.4f}', ylabel="Probability", ylim=(0, 1))
    axes[1, 0].legend(fontsize=9)
    for j, (key, name, color) in enumerate([
        ("joint_nll", "0.5 joint NLL", "#2264a5"),
        ("event_nll", "0.5 event NLL", "#d17b21"),
        ("time_rps", "0.25 time RPS", "#238b78"),
    ]):
        axes[1, 1].bar(xi + (j - 1) * .23, lab["component_gradients"][key], .23, label=name, color=color)
    axes[1, 1].scatter(xi, lab["gradient"], c="#222222", marker="D", s=23, zorder=4, label="Sum")
    axes[1, 1].axhline(0, color="#333333", lw=.8)
    axes[1, 1].set_xticks(xi, SHORT_LABELS, fontsize=8)
    axes[1, 1].set(title="Seven logit derivatives, separated by component", ylabel="Weighted dL / dz; negative means raise logit")
    axes[1, 1].legend(fontsize=8, ncol=2)
    fig.text(.5, .015,
             "One-observation gradients; parameter regularization is excluded. The step is explanatory and does not update the model.\n"
             "These derivatives concern forecast logits. They are not derivatives of market price, event time, trade return, or equity.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .94), h_pad=2.5, w_pad=2.5)
    _save_figure(fig, out, "loss_logit_diagnostic")

    p = np.array(lab["probabilities"])
    z = np.log(p)[None, :]
    times = np.unique(np.r_[np.linspace(0, 303, 607),
                           [60 - 1e-6, 60, 60 + 1e-6, 180 - 1e-6, 180, 180 + 1e-6,
                            300 - 1e-6, 300, 300 + 1e-6]])
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw={"height_ratios": [1.3, 1, 1]})
    fig.suptitle("Hard event-time labels can jump while the forecast stays fixed\n" + title, fontsize=14, y=.995)
    changes = {}
    for event, color in [("TAKE", "#2264a5"), ("STOP", "#c23b31")]:
        labels = [state_from_event(event, t) for t in times]
        losses = [path_loss_grad(z, np.array([y]))[0] for y in labels]
        axes[0].step(times, labels, where="post", c=color, lw=2, label=f"Supplied first event: {event}")
        axes[1].step(times, losses, where="post", c=color, lw=2, label=event)
        jumps = []
        for boundary in (60, 180, 300):
            before_y = state_from_event(event, boundary - 1e-6)
            after_y = state_from_event(event, boundary + 1e-6)
            before_g = path_loss_grad(z, np.array([before_y]))[1][0]
            after_g = path_loss_grad(z, np.array([after_y]))[1][0]
            jumps.append(float(np.linalg.norm(after_g - before_g)))
        changes[event] = jumps
    for ax in axes[:2]:
        for boundary in (60, 180, 300):
            ax.axvline(boundary, ls=":", c="#666666", lw=1)
        ax.set_xlim(0, 303)
        ax.set_xticks([0, 60, 120, 180, 240, 300])
        ax.legend(loc="best", fontsize=9)
    axes[0].set_yticks(np.arange(7), [s.replace("\n", " ") for s in SHORT_LABELS], fontsize=9)
    axes[0].set(ylabel="Hard target state", title="Counterfactual timing audit: move only the supplied first-event time")
    axes[1].set(ylabel="Composite path loss", xlabel="Supplied first-event time (seconds)",
                title="Loss discontinuity comes from replacing the label; forecast probabilities do not change")
    xi = np.arange(3)
    for j, (event, color) in enumerate([("TAKE", "#2264a5"), ("STOP", "#c23b31")]):
        bars = axes[2].bar(xi + (j - .5) * .32, changes[event], .32, color=color, label=event)
        axes[2].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axes[2].set_xticks(xi, ["60-second edge", "180-second edge", "300-second deadline"])
    axes[2].set(ylabel="L2 norm of logit-gradient change", ylim=(0, max(max(v) for v in changes.values()) * 1.25),
                title="Gradient-vector change across each edge: g(after) - g(before), not dL/d event time")
    axes[2].legend(fontsize=9)
    fig.text(.5, .012,
             "Exactly 60 s stays in the first bin; exactly 180 s stays in the second. At 300 s, TIMEOUT wins the barrier tie.\n"
             "A quote at 300 s still contributes to the full-horizon shadow path. The timing curves are diagnostic counterfactuals, not observed trades.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .94), h_pad=2.8)
    _save_figure(fig, out, "time_boundary_diagnostic")
    return {"representative_scene": state["scene_id"], "representative_action": "continuation_1r",
            "selection": "Predeclared first catalog scene and first action; not chosen by outcome",
            "target_index": actual_y, "loss": lab["loss"],
            "after_step_loss": lab["after_step"]["loss"], "edge_gradient_change_l2": changes}


def verify(data, out):
    data, out = Path(data).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    journal = out / f"audit_attempts_{run_id}.jsonl"
    sources_before = _source_hashes()
    game = ReplayGame(data, journal)
    input_hashes = {"catalog.json": sha(data / "catalog.json"), "manifest.json": sha(data / "manifest.json")}
    counts = {"scenes": 0, "actions": 0, "loss_checked": 0, "max_gradient_error": 0.,
              "unknown_targets": 0, "economic_pending_at_300": 0, "native_target_equivalences": 0,
              "causal_initial_poison_cases": 0,
              "historical_scenes": 0, "historical_actions": 0, "historical_native_target_equivalences": 0,
              "historical_loss_checked": 0, "control_scenes": 0, "control_actions": 0,
              "control_native_target_equivalences": 0, "control_unknown_targets": 0}
    cases, poisons, representative = [], [], None
    for scene in game.catalog["scenes"]:
        sid = scene["id"]
        is_control = bool(scene.get("synthetic", False))
        kind = "control" if is_control else "historical"
        first_state = game.start(sid)
        packet, quotes = game.cache[sid]
        for ext in ("json", "parquet"):
            input_hashes[f"{sid}.{ext}"] = sha(data / f"{sid}.{ext}")
        native_count = _native_equivalence(packet, quotes, sid)
        counts["native_target_equivalences"] += native_count
        counts[kind + "_native_target_equivalences"] += native_count
        poison = _poison_initial(game, sid, first_state)
        poison["synthetic"] = is_control
        poisons.append(poison)
        counts["causal_initial_poison_cases"] += 1
        for j, action in enumerate(ACTIONS):
            state = first_state if j == 0 else game.start(sid)
            session = state["session_id"]
            frozen = copy.deepcopy(state["predictions"])
            past = copy.deepcopy(state["past"])
            state = game.action(session, "semantic", action_id=action)
            state = game.advance(session, 299.999999)
            assert state["outcome"] is None and state["lab"] is None and not state["comparison"]
            assert state["heads"] is None and state["temporal_audit"] is None
            assert state["predictions"] == frozen and state["past"] == past
            state = game.advance(session, .000001)
            assert state["cursor_seconds"] == 300 and state["outcome"] is not None
            assert len(state["comparison"]) == 4
            check = state["lab"]["gradient_check"]
            if check is not None:
                assert check["passed"]
                counts["loss_checked"] += 1
                if not is_control:
                    counts["historical_loss_checked"] += 1
                counts["max_gradient_error"] = max(counts["max_gradient_error"], check["max_abs_error"])
            else:
                assert state["outcome"]["state_index"] == -1
                assert state["lab"]["loss"] is None and state["lab"]["gradient"] is None
                counts["unknown_targets"] += 1
                if is_control:
                    counts["control_unknown_targets"] += 1
            pending = state["outcome"]["economic_status"] == "PENDING"
            counts["economic_pending_at_300"] += pending
            if pending:
                assert state["outcome"]["economic_reward_R"] is None
                assert state["heads"]["economic"]["gradient"] is None
            if representative is None and not is_control:
                representative = {"state": copy.deepcopy(state)}
            case = {"scene_id": sid, "action_id": action, "physical_side": state["decision"]["physical_side"],
                    "synthetic": is_control, "control_kind": scene.get("control_kind"),
                    "feature_digest": past["feature_digest"], "hidden_before_300": True,
                    "past_and_forecast_frozen": True, "target_index": state["outcome"]["state_index"],
                    "clean_reward_R": state["outcome"]["clean_reward_R"],
                    "terminal_R": state["outcome"]["terminal_R"],
                    "loss": state["lab"]["loss"], "gradient_check": check,
                    "economic_pending_at_300": pending}
            state = game.advance(session, 3)
            assert state["finished"] and not state["can_advance"]
            assert state["outcome"]["economic_status"] != "PENDING"
            case.update(economic_status_at_303=state["outcome"]["economic_status"],
                        economic_reward_R=state["outcome"]["economic_reward_R"])
            cases.append(case)
            counts["actions"] += 1
            counts[kind + "_actions"] += 1
        counts["scenes"] += 1
        counts[kind + "_scenes"] += 1
        game.cache.clear()
        print(encoded({"verified_scene": sid, "actions": counts["actions"]}), flush=True)
    if representative is None:
        raise ValueError("No catalog scenes to verify")
    diagnostic = render_figures(representative, out)
    write_json(out / "representative_diagnostic.json", representative)
    sources_after = _source_hashes()
    if sources_before != sources_after:
        changed = [name for name in sorted(set(sources_before) | set(sources_after))
                   if sources_before.get(name) != sources_after.get(name)]
        raise RuntimeError("Source files changed during verification; rerun on a stable source tree: " + ", ".join(changed))
    for name, digest in input_hashes.items():
        if sha(data / name) != digest:
            raise RuntimeError(f"Prepared input changed during verification: {name}")
    artifacts = {p.name: sha(p) for p in sorted(out.iterdir())
                 if p.name in {"loss_logit_diagnostic.png", "loss_logit_diagnostic.svg",
                               "time_boundary_diagnostic.png", "time_boundary_diagnostic.svg",
                               "representative_diagnostic.json", journal.name}}
    receipt = {
        "protocol": "trader_replay_v1_verification", "status": "PASS", "counts": counts,
        "started_utc": started.isoformat(), "completed_utc": datetime.now(timezone.utc).isoformat(),
        "data": str(data), "out": str(out), "journal": str(journal),
        "command_argv": [sys.executable, "-m", "experiments.trader_replay_v1.verify",
                         "--data", str(data), "--out", str(out)],
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "numba", "pyarrow")}},
        "source_hashes": sources_after, "input_hashes": input_hashes,
        "source_lineage_manifest": game.manifest,
        "lineage_scope": "Prepared packet and quote hashes verified now. Native targets recalculated now from prepared publications. Original full-source quote hashes are preparation receipts, not rehashed by this command.",
        "causal_poison_cases": poisons, "cases": cases, "diagnostic": diagnostic, "artifacts": artifacts,
        "limits": ["Previously researched, selected scenes; this is not a new blind trading test.",
                   "Synthetic control scenes, when present, are counted separately from historical scenes and are not new market observations.",
                   "This command checks the engine and loss geometry, not browser rendering or trader skill.",
                   "The diagnostic logit step changes only an illustrative forecast; no stored model is trained.",
                   "Hard time-bin changes are not gradients through market price or event time.",
                   "Fixed one-oz BID research outcomes and separate execution assumptions are not a broker account."],
    }
    write_json(out / "receipt.json", receipt)
    print(encoded({"status": "PASS", "counts": counts, "receipt": str(out / "receipt.json")}), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.out)


if __name__ == "__main__":
    main()
