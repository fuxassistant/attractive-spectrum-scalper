"""Assemble an auditable Russian report from one completed probability study."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import check, dump
from .loss import STATES, EVENTS, distribution_marginals, encode_outcome
from .study import row_scores
from .report import build_report


NS = 1_000_000_000


def _read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _json_safe(value, key=""):
    """Keep nanosecond identity exact when browser JSON becomes JavaScript."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v, key) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and (key.endswith("_ns") or abs(value) > 2**53 - 1):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def choose_scene_rows(frame: pd.DataFrame) -> tuple[list[int], dict[int, str]]:
    """Choose prefixes only; neither known status nor any target is inspected."""
    candidates = frame.loc[frame.split.eq("test") & frame.horizon.eq(300) & ~frame.excluded_main].copy()
    candidates["selection_hash"] = candidates.origin_id.map(lambda text: hashlib.sha256(str(text).encode()).hexdigest())
    selected, reasons = [], {}
    for scale in ("local", "broad"):
        for phase in ("DRIVE", "COUNTER"):
            rows = candidates.loc[candidates.scale.eq(scale) & candidates.phase.eq(phase)].sort_values("selection_hash").head(2)
            for i in rows.index:
                selected.append(int(i))
                reasons[int(i)] = f"Два минимальных SHA256(origin_id) в группе {scale}/{phase}; будущий исход не использован."
    remaining = candidates.drop(index=selected)
    opposing = remaining.loc[remaining.x_context_large_known.eq(1) & remaining.x_context_alignment.lt(0)]
    if not opposing.empty:
        i = int(opposing.sort_values("selection_hash").index[0])
        selected.append(i)
        reasons[i] = "Известное крупное движение направлено противоположно локальному; минимальный hash среди таких префиксов."
    remaining = candidates.drop(index=selected)
    opposed_mbo = remaining.loc[remaining.x_activity_known.eq(1) & remaining.x_mbo_trade_imbalance.lt(0)]
    if not opposed_mbo.empty:
        i = int(opposed_mbo.sort_values(["x_mbo_trade_imbalance", "selection_hash"]).index[0])
        selected.append(i)
        reasons[i] = "Наиболее отрицательный ориентированный баланс исполнений MBO среди оставшихся известных префиксов."
    # An explicitly logged fallback depends only on identity, not on future.
    if len(selected) < 10:
        for i in candidates.drop(index=selected).sort_values("selection_hash").head(10 - len(selected)).index:
            selected.append(int(i))
            reasons[int(i)] = "Дополнение до десяти сцен по минимальному hash: заданная дополнительная категория отсутствует."
    if selected:
        same_origin = frame.loc[frame.origin_id.eq(frame.origin_id.iloc[selected[0]]) & frame.horizon.eq(900)]
        if len(same_origin) != 1:
            raise AssertionError("Expected one longer-horizon forecast for selected origin")
        i = int(same_origin.index[0])
        selected.append(i)
        reasons[i] = "Тот же первый префикс при H=900 для сравнения горизонтов; будущий исход не использован."
    return selected, reasons


def _downsample(qt: np.ndarray, qp: np.ndarray, good: np.ndarray, left: int, right: int,
                origin_ns: int, critical_ns=(), max_points=800, epochs=None) -> list[dict]:
    if right <= left:
        return []
    indexes = set(np.linspace(left, right - 1, min(max_points, right - left), dtype=np.int64).tolist())
    native = qp[left:right]
    indexes.update((left + int(np.argmin(native)), left + int(np.argmax(native))))
    for clock in critical_ns:
        at = int(np.searchsorted(qt, int(clock), side="left"))
        for point in (at - 1, at):
            if left <= point < right:
                indexes.add(point)
    # Preserve breaks on invalid publications; prices on such records are hidden.
    valid = good[left:right]
    changes = np.flatnonzero(valid[1:] != valid[:-1]) + left + 1
    for at in changes:
        indexes.update((int(at - 1), int(at)))
    breaks = (np.diff(qt[left:right]) > 30 * NS)
    if epochs is not None:
        breaks |= np.diff(epochs[left:right]) != 0
    broken_at = set((np.flatnonzero(breaks) + left + 1).tolist())
    for at in broken_at:
        indexes.update((int(at - 1), int(at)))
    result = []
    for i in sorted(indexes):
        seconds = (int(qt[i]) - origin_ns) / NS
        if i in broken_at:
            result.append({"seconds": seconds, "price": None})
        result.append({"seconds": seconds, "price": float(qp[i]) / (2 * NS) if good[i] else None})
    return result


def _context(row: dict) -> dict:
    keep = {k: v for k, v in row.items() if k.startswith(("x_context_", "x_memory_", "x_clock_", "x_activity_", "x_mbo_"))}
    for key in ("clock_bucket", "mbo_scope", "mbo_status", "mbo_available_ns", "mbo_window_end_ns", "recognized_ns", "anchor_ns", "extreme_ns"):
        if key in row:
            keep[key] = row[key]
    return {
        "meaning": {
            "phase": "Наблюдаемая текущая фаза, не ретроспективный успешный откат.",
            "memory": "Доля закрытий минут около anchor/extreme и давность последнего такого закрытия. Это прокси близости, не время пребывания и не число касаний.",
            "MBO": "Общий 30-секундный поток/книга в стороне движения. Привязка действий конкретных заявок к anchor/extreme не выполнена.",
            "schedule": "Часовые шаблоны с timezone/DST, отдельно от поведения. Полный биржевой праздничный календарь и новости не используются.",
        },
        "observations": keep,
    }


def make_scenes(frame: pd.DataFrame, input_dir: Path, study_dir: Path) -> tuple[list[dict], dict]:
    selected, reasons = choose_scene_rows(frame)
    selected_array = np.array(selected, dtype=int)
    predictions = {}
    with np.load(study_dir / "predictions.npz") as archive:
        for name in archive.files:
            p = archive[name]
            if p.shape != (len(frame), len(STATES)):
                raise AssertionError(f"Prediction dimensions disagree for {name}")
            predictions[name] = distribution_marginals(p[selected_array])
    manifest = _read(input_dir / "manifest.json")
    receipts = {r["date"]: r for r in manifest["receipts"]}
    source_checks = {}
    scene_by_index = {}
    for date in sorted(set(frame.date.iloc[selected])):
        receipt = receipts[date]
        market = Path(receipt["source"])
        for name in ("manifest.json", "quotes.parquet"):
            path = market / name
            source_checks[str(path)] = check(path, receipt["source_hashes"][str(path)])
        q = pd.read_parquet(market / "quotes.parquet")
        qt = q.available_ns.to_numpy(np.int64)
        qp = q.bid_nano.to_numpy(np.int64) + q.ask_nano.to_numpy(np.int64)
        epochs = q.epoch.to_numpy(np.int64)
        good = (q.valid & q.epoch.ge(0) & q.bid_nano.gt(0) & q.ask_nano.gt(q.bid_nano)).to_numpy(bool)
        for position, index in enumerate(selected):
            if frame.date.iloc[index] != date:
                continue
            row = frame.iloc[[index]].to_dict("records")[0]
            t, h = int(row["t_ns"]), int(row["horizon"])
            begin = max(int(row["anchor_ns"]) - 60 * NS, t - 1200 * NS)
            past_left, boundary, end = (int(np.searchsorted(qt, begin, "left")),
                                       int(np.searchsorted(qt, t, "right")),
                                       int(np.searchsorted(qt, t + h * NS, "right")))
            origin_ordinal = boundary - 1
            if origin_ordinal < 0 or int(qp[origin_ordinal]) != int(row["price2"]):
                raise AssertionError("Scene origin and exact native mid disagree")
            critical = [int(row["anchor_ns"]), int(row["extreme_ns"]), t]
            if int(row["event_ns"]) >= 0:
                critical.append(int(row["event_ns"]))
            target_fields = ("known", "event", "event_ns", "event_seconds", "depth", "extension", "depth_bin", "extension_bin", "time_bin", "state_index", "release_ns", "native_updates")
            target = {k: row[k] for k in target_fields}
            target["time_seconds"] = row["event_seconds"] if row["known"] and row["event"] != "NONE" else None
            prediction = {}
            for name, marginal in predictions.items():
                prediction[name] = {"event_probs": dict(zip(EVENTS, marginal["event"][position])),
                                    "event_time_probs": marginal["event_time"][position],
                                    "depth_cdf": marginal["depth_cdf"][position],
                                    "extension_cdf": marginal["extension_cdf"][position]}
            scene_by_index[index] = {
                "id": row["origin_id"] + f":H{h}", "date": date, "symbol": row["symbol"],
                "scale": row["scale"], "phase": str(row["phase"]).lower(), "side": int(row["side"]),
                "origin_ns": str(t), "origin_price": int(row["price2"]) / (2 * NS),
                "anchor_price": int(row["anchor2"]) / (2 * NS), "extreme_price": int(row["extreme2"]) / (2 * NS),
                "A": float(row["amplitude"]), "horizon_seconds": h,
                "past": _downsample(qt, qp, good, past_left, boundary, t, critical, epochs=epochs),
                "future": _downsample(qt, qp, good, boundary, end, t, critical, epochs=epochs),
                "target": target, "context": _context(row), "predictions": prediction,
                "description": reasons[index], "selected_without_target": True,
                "plot_price": "native quote mid; rendering decimated, native extrema and first-event publications preserved",
            }
    return [scene_by_index[i] for i in selected], {
        "selection_rule": "2 SHA256-lowest per scale/phase in test H300; then context opposition and strongest opposed observed trade imbalance; H900 for first selected origin.",
        "selection_uses_known_or_future": False,
        "selected_frame_indices": selected, "selected_origins_horizons": [scene_by_index[i]["id"] for i in selected],
        "source_files_checked": source_checks,
    }


def loss_diagnostics() -> list[dict]:
    truth = encode_outcome("DEEP", 1, 2, 2)
    cases = [
        ("Правильное состояние", ("DEEP", 1, 2, 2)),
        ("Соседний диапазон глубины", ("DEEP", 1, 1, 2)),
        ("Дальняя ошибка масштаба", ("DEEP", 1, 1, 0)),
        ("Противоположный порядок", ("EXTEND", 1, 2, 2)),
        ("Неправильное время", ("DEEP", 0, 2, 2)),
    ]
    rows = []
    for name, state in cases:
        p = np.full((1, len(STATES)), .15 / (len(STATES) - 1))
        p[0, encode_outcome(*state)] = .85
        scores = row_scores(p, np.array([truth]))
        rows.append({"name": name, "truth": ["DEEP", 1, 2, 2], "forecast_mode": state,
                     "mode_probability": .85, **{key: float(value[0]) for key, value in scores.items()},
                     "scope": "Synthetic distribution audit only; not fitted market predictions."})
    if not rows[0]["structured_loss"] < rows[1]["structured_loss"] < rows[2]["structured_loss"]:
        raise AssertionError("Ordinal loss diagnostic has an unexpected ranking")
    return rows


def _summary(frame: pd.DataFrame, metrics: pd.DataFrame, coherence: list[dict], fits: dict) -> dict:
    active = frame.loc[~frame.excluded_main]
    splits = {str(k): int(v) for k, v in active.groupby("split").date.nunique().to_dict().items()}
    primary = metrics.loc[metrics.split.eq("test") & metrics.horizon.eq(300)]
    factual = []
    for name in ("frequency", "geometry", "mbo", "mbo_joint_nll", "mbo_recent2"):
        row = primary.loc[primary.variant.eq(name)]
        if len(row) == 1:
            r = row.iloc[0]
            factual.append(f"{name}: составной loss {r.structured_loss:.4f}; NLL события/времени {r.transition_nll:.4f}; "
                           f"RPS глубины {r.depth_rps:.4f}; RPS продолжения {r.extension_rps:.4f} на H=300.")
    violations = any(r.get("depth_violations", 0) or r.get("extension_violations", 0) for r in coherence)
    conclusions = [
        f"Обучение: {splits.get('train', 0)} дней; проверка настроек: {splits.get('validation', 0)}; последующая оценка: {splits.get('test', 0)}. Все даты ранее исследовались, новой слепой проверки здесь нет.",
        "Начальное описание включает геометрию и общую активность. Далее добавлены порядок движения, крупный контекст/память, расписание и глобальный MBO.",
        "Таргет описывает новый встречный масштаб, продвижение за старый край, порядок первого события и время. Успех сделки не измеряется.",
        *factual,
        ("Есть противоречия прогнозов между H=300 и H=900. Согласованность 73 состояний внутри одного горизонта не распространяется автоматически на разные сроки."
         if violations else "В сохранённой проверке CDF глубины и продолжения между двумя горизонтами нарушений не обнаружено; проверяются именно эти неравенства."),
    ]
    indexed = primary.set_index("variant")
    if {"mbo", "mbo_joint_nll"} <= set(indexed.index):
        custom, plain = indexed.loc["mbo"], indexed.loc["mbo_joint_nll"]
        delta = custom.structured_loss - plain.structured_loss
        conclusions.append(f"Обучение с custom loss против обычного joint NLL на том же полном представлении: "
                           f"разница итогового составного loss {delta:+.6f} на H=300. "
                           f"Разница NLL события/времени {custom.transition_nll - plain.transition_nll:+.6f}. "
                           "Меньше означает лучше; улучшение одной части не означает улучшения общей оценки.")
    if {"path", "geometry"} <= set(indexed.index):
        a, b = indexed.loc["path"], indexed.loc["geometry"]
        conclusions.append(f"Добавление истории движения к геометрии: составной loss меняется на {a.structured_loss-b.structured_loss:+.6f}, "
                           f"условный NLL выбора DEEP/EXTEND на {a.conditional_transition_nll-b.conditional_transition_nll:+.6f}. "
                           "Масштаб/время и выбор первого события нужно оценивать раздельно.")
    for variant, base in (("geometry_recent2", "geometry"), ("mbo_recent2", "mbo")):
        if {variant, base} <= set(indexed.index):
            conclusions.append(f"Коррекция по свежим завершённым эпизодам {variant}: "
                               f"разница составного loss относительно {base} "
                               f"{indexed.loc[variant].structured_loss-indexed.loc[base].structured_loss:+.6f} на H=300.")
    failed = [name for name, fit in fits.items() if not fit.get("converged", False)]
    if failed:
        conclusions.append("Оптимизатор не отметил сходимость для: " + ", ".join(failed) + ". Это ограничение результатов, статус показан ниже.")
    return {"conclusions": conclusions, "actual_days": splits, "origins": int(frame.origin_id.nunique()),
            "target_rows": len(frame), "unknown_target_rows": int((~frame.known).sum()),
            "cross_horizon_violation_present": violations, "nonconverged_models": failed,
            "economic_scope": "No trading policy, executions, PnL, capital or news used in selection."}


def assemble(input_dir: Path, study_dir: Path, sensitivity_path: Path | None = None) -> Path:
    input_dir, study_dir = input_dir.resolve(), study_dir.resolve()
    required = ("observations.parquet", "predictions.npz", "metrics.csv", "conditional_metrics.csv",
                "paired_day_contrasts.json", "fits.json", "prediction_numerics.json", "cross_horizon_prediction_coherence.json", "protocol.json", "manifest.json")
    absent = [name for name in required if not (study_dir / name).exists()]
    if absent:
        raise FileNotFoundError(f"Study is not complete: {absent}")
    manifest = _read(study_dir / "manifest.json")
    if manifest["input_manifest_sha256"] != digest(input_dir / "manifest.json"):
        raise AssertionError("Study references a different input manifest")
    for name in required:
        if name in manifest["artifacts"]:
            check(study_dir / name, manifest["artifacts"][name])
    frame = pd.read_parquet(study_dir / "observations.parquet").reset_index(drop=True)
    metrics = pd.read_csv(study_dir / "metrics.csv")
    protocol = _read(study_dir / "protocol.json")
    cfg = protocol["config"]
    sensitivity_path = sensitivity_path.resolve() if sensitivity_path is not None else study_dir / "sensitivity.json"
    sensitivity = _read(sensitivity_path, {})
    sensitivity_receipt = {"path": str(sensitivity_path), "status": "LOADED" if sensitivity else "MISSING",
                           "sha256": digest(sensitivity_path) if sensitivity else None}
    if sensitivity and sensitivity["input_manifest_sha256"] != digest(input_dir / "manifest.json"):
        raise AssertionError("Sensitivity uses a different input manifest")
    fits = _read(study_dir / "fits.json")
    coherence = _read(study_dir / "cross_horizon_prediction_coherence.json")
    numerics = _read(study_dir / "prediction_numerics.json")
    scenes, scene_checks = make_scenes(frame, input_dir, study_dir)
    summary = _summary(frame, metrics, coherence, fits)
    data = {
        "protocol": {**protocol, "loss_weights": cfg["loss_weights"], "scale_bin_edges": cfg["scale_bin_edges"],
                     "horizons_seconds": cfg["horizons_seconds"], "horizon_seconds": cfg["primary_horizon"],
                     "actual_days": summary["actual_days"],
                     "prior_runs": "Prior study attempts are superseded numerical/optimizer/calibration diagnostics; current tables use only this study directory."},
        "summary": summary, "metrics": metrics.to_dict("records"),
        "conditional_metrics": pd.read_csv(study_dir / "conditional_metrics.csv").to_dict("records"),
        "paired_day_contrasts": _read(study_dir / "paired_day_contrasts.json"),
        "fits": fits, "prediction_numerics": numerics, "cross_horizon_prediction_coherence": coherence,
        "sensitivity": sensitivity,
        "semantic_review": _read(study_dir / "semantic_review.json", {}),
        "report_ui_qa": _read(study_dir / "render_qa.json", {"browser_interaction_verified": False,
                               "limitation": "Сборщик не выполняет браузерную проверку взаимодействий и мобильной компоновки."}),
        "scenes": scenes, "loss_diagnostics": loss_diagnostics(),
        "checks": {"input_verification": _read(input_dir / "verification.json", {"status": "NOT_AVAILABLE"}),
                   "scene_assembly": scene_checks,
                   "prediction_numerics": numerics,
                   "cross_horizon_prediction_coherence": coherence,
                   "sensitivity_artifact": sensitivity_receipt,
                   "study_input_manifest_matches": True,
                   "study_reported_artifact_hashes_checked": True},
    }
    dump(study_dir / "report_data.json", _json_safe(data))
    result = build_report(study_dir)
    dump(study_dir / "assembly_receipt.json", {"input": str(input_dir), "study": str(study_dir),
         "report_data_sha256": digest(study_dir / "report_data.json"), "report_html_sha256": digest(result),
         "assemble_sha256": digest(Path(__file__)), "report_renderer_sha256": digest(Path(__file__).with_name("report.py")),
         "sensitivity_artifact": sensitivity_receipt,
         "scene_selection": scene_checks, "price_source": "native mid", "absolute_nanosecond_clocks_json_strings": True})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--sensitivity", type=Path, default=None,
                        help="Explicit sensitivity JSON; default is STUDY/sensitivity.json. Missing is recorded.")
    args = parser.parse_args()
    print(assemble(ROOT / args.input, ROOT / args.study,
                   ROOT / args.sensitivity if args.sensitivity is not None else None))


if __name__ == "__main__":
    main()
