"""Russian semantic audit for relative episode targets; no external web assets.

The renderer consumes report_data.json.  It never selects market scenes by their
future targets.  A price-only view and a revealed view are distinct PNGs; the
price-only axis limits depend only on the prefix and frozen experiment geometry.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EVENT_NAMES = {"NONE": "Ни одна граница", "DEEP": "Углубление первым", "EXTEND": "Продолжение первым"}
PHASE_NAMES = {"drive": "Отход от края < 15% A", "counter": "Отход от края ≥ 15% A"}
COLORS = {"NONE": "#82909a", "DEEP": "#b14a6c", "EXTEND": "#418675"}


def _number(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (ValueError, TypeError):
        return default


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _fmt(value: Any, digits: int = 4) -> str:
    number = _number(value)
    if math.isfinite(number) and 0 < abs(number) < 10 ** (-digits):
        return f"{number:.3g}"
    return f"{number:.{digits}f}" if math.isfinite(number) else "нет данных"


def _points(rows: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(rows, list):
        return np.array([]), np.array([])
    points = [(_number(r.get("seconds")), _number(r.get("price"))) for r in rows if isinstance(r, dict)]
    # A nonfinite price deliberately breaks the line across unsupported data.
    points = [(t, p) for t, p in points if math.isfinite(t)]
    if not points:
        return np.array([]), np.array([])
    points.sort(key=lambda x: x[0])
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "#ffffff", "figure.facecolor": "#ffffff",
        "axes.labelcolor": "#283c47", "text.color": "#283c47",
        "xtick.color": "#52636c", "ytick.color": "#52636c",
    })


def _save(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _scene_figure(scene: dict, path: Path, reveal: bool, protocol: dict) -> None:
    pt, pp = _points(scene.get("past", []))
    ft, fp = _points(scene.get("future", []))
    pt, pp = pt[pt <= 0], pp[pt <= 0]
    ft, fp = ft[ft >= 0], fp[ft >= 0]
    q0 = _number(scene.get("origin_price"), float(pp[-1]) if pp.size else 0.0)
    anchor = _number(scene.get("anchor_price"), q0)
    extreme = _number(scene.get("extreme_price"), q0)
    amp = max(_number(scene.get("A"), abs(extreme - anchor)), 1e-9)
    side = 1 if _number(scene.get("side"), 1) >= 0 else -1
    target = scene.get("target", {})
    # Never read a future target to position a boundary on the prefix chart.
    deep = q0 - side * 0.25 * amp
    extend = extreme + side * 0.25 * amp
    horizon = _number(scene.get("horizon_seconds", scene.get("horizon")),
                      _number(protocol.get("horizon_seconds"), 300))
    # The hidden figure's extent cannot disclose a future high, low or first-hit time.
    extent = np.concatenate([pp, np.array([q0, anchor, extreme, deep, extend])])
    if reveal and fp.size:
        extent = np.concatenate([extent, fp])
    extent = extent[np.isfinite(extent)]
    span = max(float(extent.max() - extent.min()), amp)
    ymin, ymax = float(extent.min() - 0.13 * span), float(extent.max() + 0.17 * span)
    xmin = min(float(pt.min()) if pt.size else -horizon, -1)
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    fig.subplots_adjust(left=0.09, right=0.87, bottom=0.18, top=0.84)
    ax.plot(pt, pp, color="#294f64", lw=1.6, label="Доступное прошлое")
    ax.scatter([0], [q0], color="#203d50", s=40, zorder=5)
    ax.axvline(0, color="#293e4a", lw=1)
    ax.axhline(anchor, color="#a2adb2", lw=1, ls=":", label="Начало опорного движения")
    ax.axhline(extreme, color="#667b88", lw=1, ls="-.", label="Известный край движения")
    ax.axhline(deep, color=COLORS["DEEP"], lw=1.3, ls="--", label="Ещё 0,25 A против движения")
    ax.axhline(extend, color=COLORS["EXTEND"], lw=1.3, ls="--", label="Ещё 0,25 A за прежним краем")
    if reveal:
        ax.plot(np.r_[0, ft], np.r_[q0, fp], color="#c28132", lw=1.65, label="Последующий путь",
                drawstyle="steps-post" if scene.get("synthetic") else "default")
        event = str(target.get("event", ""))
        hit_t = _number(target.get("time_seconds"))
        if event != "NONE" and math.isfinite(hit_t):
            ax.axvline(hit_t, color=COLORS.get(event, "#595959"), ls=":", lw=1.1)
            ax.text(hit_t, ymax - 0.04 * span, EVENT_NAMES.get(event, event), ha="center", va="top", fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"})
    else:
        ax.axvspan(0, horizon, color="#edf1f3", alpha=0.8)
        ax.text(horizon / 2, (ymin + ymax) / 2, "Будущее скрыто\nПрогноз выпускается здесь", ha="center", va="center",
                fontsize=12, color="#596c77", bbox={"facecolor": "#edf1f3", "edgecolor": "none", "pad": 8})
    ax.set(xlim=(xmin, horizon), ylim=(ymin, ymax), xlabel="Секунды относительно момента прогноза", ylabel="Цена, $ за унцию")
    ax.grid(alpha=0.13)
    sec = ax.secondary_yaxis("right", functions=(lambda y: side * (y - q0) / amp,
                                                 lambda y: q0 + side * y * amp))
    sec.set_ylabel("Изменение от текущей цены / A")
    phase = PHASE_NAMES.get(str(scene.get("phase", "")), str(scene.get("phase", "не задана")))
    label = "Учебная синтетика" if scene.get("synthetic") else str(scene.get("date", "Рыночная сцена"))
    fig.suptitle(f"{label} · {phase} · масштаб {scene.get('scale', '?')}", fontsize=13, fontweight="bold", x=0.09, ha="left")
    ax.set_title(f"A = {amp:.3f}; текущая цена {q0:.3f}; направление опорного движения {'вверх' if side > 0 else 'вниз'}", fontsize=10, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)
    _save(fig, path)


def _synthetic_scenes() -> list[dict]:
    def points(values: list[tuple[float, float]]) -> list[dict]:
        return [{"seconds": t, "price": p} for t, p in values]

    past = points([(-120, 100), (-90, 104), (-60, 110), (-30, 109), (0, 108)])
    base = {"date": "Синтетика", "scale": "A = 10", "phase": "counter", "side": 1,
            "origin_price": 108, "anchor_price": 100, "extreme_price": 110, "A": 10,
            "horizon_seconds": 300, "past": past, "synthetic": True, "predictions": {},
            "context": {"source": "Ручная конструкция для проверки смысла таргета. Не входит в метрики обучения."}}
    scenes = []
    for ident, future, event, description in [
        ("synthetic_order_deep", [(0, 108), (60, 105), (180, 114), (300, 110)], "DEEP",
         "Минимум 105 и максимум 114 совпадают со второй сценой. Здесь раньше достигается граница углубления."),
        ("synthetic_order_extend", [(0, 108), (60, 114), (180, 105), (300, 110)], "EXTEND",
         "Те же минимум 105 и максимум 114. Первое событие другое: раньше достигается граница продолжения."),
    ]:
        scenes.append({**base, "id": ident,
                       "description": "Проверка порядка событий: сравните две синтетические последовательности после открытия будущего.",
                       "reveal_description": description, "future": points(future),
                       "target": {"known": True, "event": event, "time_seconds": 60,
                                  "depth": 0.3, "extension": 0.4, "depth_bin": 1, "extension_bin": 1,
                                  "deep_boundary": 105.5, "extend_boundary": 112.5,
                                  "time_note": "Момент первого наблюдения на дискретной синтетической сетке."}})
    scenes.append({**base, "id": "synthetic_already_seen", "description":
                   "До прогноза цена уже отошла от 110 до 108. Эти 0,2 A не должны входить в глубину будущего движения.",
                   "reveal_description": "После прогноза минимум равен 107,5: дополнительная глубина только 0,05 A.",
                   "future": points([(0, 108), (60, 107.5), (180, 109), (300, 110)]),
                   "target": {"known": True, "event": "NONE", "time_seconds": None,
                              "depth": 0.05, "extension": 0.0, "depth_bin": 0, "extension_bin": 0,
                              "deep_boundary": 105.5, "extend_boundary": 112.5}})
    return scenes


def _metrics_figure(metrics: list[dict], path: Path) -> bool:
    fields = [("structured_loss", "Составной loss"), ("transition_nll", "NLL события и времени"),
              ("depth_rps", "RPS глубины"), ("extension_rps", "RPS продолжения")]
    usable = [r for r in metrics if isinstance(r, dict)]
    primary = [r for r in usable if r.get("split") == "test" and r.get("horizon") == 300]
    if primary:
        usable = primary
    if not usable:
        return False
    fig, axes = plt.subplots(2, 2, figsize=(11.5, max(6.2, len(usable) * 0.28 + 3.6)))
    labels = [str(r.get("variant", "?")) + (" · " + str(r["split"]) if r.get("split") else "") for r in usable]
    for ax, (field, title) in zip(axes.flat, fields):
        values = [_number(r.get(field)) for r in usable]
        ax.barh(np.arange(len(usable)), values, color="#567f90", height=0.63)
        ax.set_yticks(np.arange(len(usable)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Меньше = лучше", fontsize=9)
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Последующая оценка · H=300 секунд" if primary else "Качество прогнозов на указанных блоках", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, path)
    return True


def _diagnostics_figure(rows: list[dict], path: Path) -> bool:
    usable = [(str(r.get("name", r.get("variant", r.get("case", "?")))),
               _number(r.get("structured_loss", r.get("loss")))) for r in rows if isinstance(r, dict)]
    usable = [(name, score) for name, score in usable if math.isfinite(score)]
    if not usable:
        return False
    fig, ax = plt.subplots(figsize=(10.8, max(3.2, 0.48 * len(usable))))
    ax.barh([r[0] for r in usable], [r[1] for r in usable], color="#9b697c")
    ax.invert_yaxis()
    ax.set_title("Проверка поведения custom loss", loc="left", fontweight="bold")
    ax.set_xlabel("Значение функции потерь, меньше = лучше")
    ax.grid(axis="x", alpha=0.15)
    _save(fig, path)
    return True


def _table(rows: list[dict], columns: list[tuple[str, str]], numeric: set[str] | None = None) -> str:
    if not rows:
        return '<p class="muted">Таблица пока не передана в отчёт.</p>'
    numeric = numeric or set()
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        cells = []
        for key, _ in columns:
            value = _fmt(row.get(key)) if key in numeric else str(row.get(key, ""))
            cells.append(f"<td>{html.escape(value)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return '<div class="table-wrap"><table><thead><tr>' + head + '</tr></thead><tbody>' + "".join(body) + "</tbody></table></div>"


def _extra_sections(data: dict) -> str:
    """Expose sensitivity and limitations without turning them into admission."""
    pieces = []
    semantic = data.get("semantic_review", {})
    if semantic:
        rows = []
        for record in semantic.get("horizons", []):
            timing = record.get("first_event_timing", {})
            bins = timing.get("time_bins", [])
            first = next((b for b in bins if b.get("value") == 0), {})
            terminal = record.get("terminal_after_excursion", {})
            local_counter = next((r for r in record.get("phase_scale_targets", [])
                                  if r.get("scale") == "local" and r.get("phase") == "COUNTER"), {})
            h = record.get("horizon_seconds")
            rows.append({"horizon": h, "supported": record.get("supported_targets"),
                         "median_time": timing.get("event_seconds_quantiles", {}).get("0.5"),
                         "first_bin_seconds": .2 * h, "first_bin_percent": first.get("percent"),
                         "return_percent": terminal.get("extension_hit_then_terminal_nonpositive_percent_of_hits"),
                         "local_counter_top": local_counter.get("depth_top_bin_percent")})
        columns = [("horizon", "H, сек."), ("supported", "Известных исходов"), ("median_time", "Медиана первого события, сек."),
                   ("first_bin_seconds", "Первый интервал, сек."), ("first_bin_percent", "Событий в первом интервале, %"),
                   ("return_percent", "U ≥ 0,25, затем конец у q₀ или за ним против движения, %"),
                   ("local_counter_top", "Локальный COUNTER: D ≥ 1,5, %")]
        cohort = semantic.get("cohort", {})
        pieces.append('<section id="semantic-results"><h2>Чего этот таргет пока не различает</h2><p>' +
                      f'Описательная проверка всех {cohort.get("main_days", "?")} основных дней и {cohort.get("main_origins", "?")} префиксов. '
                      'Это более широкий набор, чем 25 дней последующей оценки моделей.</p>' +
                      _table(rows, columns, {"median_time", "first_bin_percent", "return_percent", "local_counter_top"}) +
                      '<p>Доля событий в первом интервале считается среди состоявшихся DEEP/EXTEND. '
                      'Доля возврата после расширения считается среди путей, достигших U ≥ 0,25. '
                      'В числителе конечная цена равна q₀ или находится за q₀ против опорного движения: s·(q(H)−q₀) ≤ 0. '
                      'q₀ означает цену в момент выпуска прогноза. D и U уже разделены на A и безразмерны.</p>'
                      '<div class="notice">Максимальное расширение за прежний край не означает удержание результата. '
                      'Конечная цена, длительность удержания, повторные пересечения и порядок после первого события '
                      'не входят в 73 состояния. Верхний диапазон объединяет все движения от 1,5 A и выше.</div>'
                      '<p>В следующей постановке стоит отдельно проверить удержание после расширения и возврат. '
                      'Текущие зафиксированные таргеты сохранены для завершённого сравнения.</p>'
                      '<details><summary>Полная семантическая проверка и знаменатели</summary><pre>' +
                      html.escape(json.dumps(_clean(semantic), ensure_ascii=False, indent=2)) + '</pre></details></section>')
    sensitivity = data.get("sensitivity", {})
    if sensitivity:
        rows = []
        for record in sensitivity.get("by_variant", []):
            fractions = record.get("first_event_fractions_among_known", {})
            rows.append({**record, "none": fractions.get("NONE"), "deep": fractions.get("DEEP"),
                         "extend": fractions.get("EXTEND"),
                         "d50": record.get("depth_quantiles", {}).get("q50"),
                         "u50": record.get("extension_quantiles", {}).get("q50")})
        columns = [("variant", "Организатор"), ("origins", "Наблюдений"), ("unique_episodes", "Эпизодов"),
                   ("median_amplitude", "Медиана A"), ("none", "Доля NONE"), ("deep", "Доля DEEP"),
                   ("extend", "Доля EXTEND"), ("d50", "Медиана D"), ("u50", "Медиана U"),
                   ("median_first_event_seconds", "Первое событие, медиана сек.")]
        table = _table(rows, columns, {key for key, _ in columns[3:]})
        pieces.append('<section id="sensitivity"><h2>Чувствительность разделения прошлого</h2>'
                      '<p>Четыре заранее заданные даты: 22 июня, 13 июля, 3 и 24 августа 2026. '
                      'Меняется порог текущей фазы или масштабы выделения движений. Определение будущего остаётся фиксированным; H=300.</p>'
                      '<p>Эти частоты показывают, как меняется состав эпизодов и предмет измерения. '
                      'Модели заново не обучались, лучший организатор по исходам не выбирался.</p>' + table +
                      '<details><summary>Пересечение наблюдений и полная проверка чувствительности</summary><pre>' +
                      html.escape(json.dumps(_clean(sensitivity), ensure_ascii=False, indent=2)) + '</pre></details></section>')
    coherence = data.get("cross_horizon_prediction_coherence", [])
    if coherence:
        any_bad = any(r.get("depth_violations", 0) or r.get("extension_violations", 0) for r in coherence)
        columns = [("variant", "Модель"), ("pairs", "Пар H300/H900"), ("depth_violations", "Нарушений D"),
                   ("extension_violations", "Нарушений U"), ("comparisons", "Сравнений на каждый масштаб"),
                   ("maximum_depth_violation", "Макс. рост CDF D"), ("maximum_extension_violation", "Макс. рост CDF U")]
        note = ('Есть противоречия между прогнозами разных горизонтов. Согласованность исходов внутри H '
                'не даёт согласованности между H300 и H900.' if any_bad else
                'В сохранённых проверках этих неравенств нарушений не обнаружено.')
        pieces.append('<section id="coherence"><h2>Согласованность прогнозов между сроками</h2><div class="notice">' + note + '</div>'
                      '<p>При одинаковом прошлом максимум будущего D или U за 900 секунд не может быть меньше '
                      'максимума за 300 секунд. Поэтому прогнозная CDF на каждой границе должна не возрастать. '
                      'Число нарушений считается по трём границам на каждый префикс, допуск 10⁻⁸.</p>' +
                      _table(coherence, columns, {"maximum_depth_violation", "maximum_extension_violation"}) + '</section>')
    if data.get("paired_day_contrasts"):
        cols = [("variant", "Вариант"), ("baseline", "Сравнение"), ("horizon", "H, сек."),
                ("metric", "Метрика"), ("days", "Дней"), ("mean_difference", "Разница"),
                ("interval_low", "Нижняя 95%"), ("interval_high", "Верхняя 95%")]
        pieces.append('<section><h2>Прибавка сложности и разброс между днями</h2>'
                      '<p>Разница вычислена как вариант минус сравнение; отрицательное значение означает меньшую ошибку. '
                      'Интервалы получены повторной выборкой парных дней. Они описательные и не скорректированы за весь набор сравнений.</p>' +
                      _table(data["paired_day_contrasts"], cols, {"mean_difference", "interval_low", "interval_high"}) +
                      '<details><summary>Разбивка по фазам, масштабам, времени и контракту</summary>' +
                      _table(data.get("conditional_metrics", []), [("variant", "Модель"), ("split", "Блок"),
                             ("group_fields", "Разделение"), ("group", "Группа"), ("n", "N"),
                             ("structured_loss", "Loss"), ("transition_nll", "NLL события/времени")],
                             {"structured_loss", "transition_nll"}) + '</details></section>')
    if data.get("fits"):
        rows = [{"variant": name, **record} for name, record in data["fits"].items()]
        cols = [("variant", "Модель"), ("converged", "Сходимость"), ("iterations", "Итераций"),
                ("initial_objective", "Начальный objective"), ("final_objective", "Конечный objective"),
                ("max_abs_gradient", "Макс. градиент")]
        pieces.append('<section><h2>Численное состояние обучения</h2>' + _table(rows, cols,
                      {"initial_objective", "final_objective", "max_abs_gradient"}) +
                      '<details><summary>Вероятности, нормировка и порог численного логарифма</summary><pre>' +
                      html.escape(json.dumps(_clean(data.get("prediction_numerics", [])), ensure_ascii=False, indent=2)) + '</pre></details></section>')
    return "".join(pieces)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Относительные эпизоды · смысл таргета и прогноз</title>
<style>
:root{--ink:#243c49;--muted:#61717a;--line:#dbe3e6;--blue:#315d74;--paper:#f3f6f7;--pink:#ad4969;--green:#3a7c6b}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1250px;margin:auto;padding:32px 24px 60px}header{padding:18px 0 24px;max-width:1000px}h1{font-size:clamp(29px,4.5vw,46px);line-height:1.13;letter-spacing:-.025em;margin:12px 0 20px}h2{font-size:25px;line-height:1.3;margin:0 0 16px}h3{font-size:18px;margin:0 0 8px}p{margin:9px 0 15px}.eyebrow{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--blue)}.muted{color:var(--muted)}
section{background:white;border:1px solid var(--line);border-radius:18px;padding:27px;margin:18px 0;scroll-margin-top:16px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{padding:18px;background:#f5f8f9;border:1px solid #e5ecef;border-radius:12px}.card p{font-size:14px;margin-bottom:0}.layer{font-size:12px;color:var(--blue);letter-spacing:.08em}.notice{border-left:3px solid #b9873f;padding:8px 16px;background:#fcf8f1;font-size:14px;margin:16px 0}.formula{font:17px/1.8 ui-monospace,SFMono-Regular,Consolas,monospace;padding:18px;background:#f3f6f7;border-radius:10px;overflow-x:auto;white-space:pre-wrap}
nav{display:flex;gap:9px;flex-wrap:wrap}nav a{color:var(--blue);font-size:14px;text-decoration:none;padding:6px 10px;border:1px solid var(--line);border-radius:8px}label{display:block;font-size:13px;font-weight:600;margin:0 0 6px}select{width:100%;max-width:100%;padding:11px 12px;border:1px solid #b9c9d1;border-radius:8px;background:white;color:var(--ink);font:inherit;font-size:14px}.controls{display:grid;grid-template-columns:2fr 1fr;gap:16px;margin:20px 0}.switch{display:flex;align-items:center;gap:10px;font-size:15px;font-weight:500;margin:15px 0}.switch input{width:19px;height:19px;accent-color:var(--blue)}.pill{display:inline-block;font-size:12px;background:#eaf1f4;border-radius:20px;padding:4px 10px;margin:0 6px 8px 0}.synthetic{background:#fbefd9;color:#75501c}.figure{display:block;width:100%;height:auto;border-radius:7px;margin:10px 0}.caption{font-size:13px;color:var(--muted)}.scene-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.detail{border:1px solid var(--line);border-radius:12px;padding:18px;min-width:0}#actual{border-color:#e7cba8;background:#fffcf7}#actual[hidden]{display:none}.bars{display:grid;gap:12px;margin:15px 0}.bar-label{display:flex;justify-content:space-between;gap:12px;font-size:14px}.track{height:9px;border-radius:8px;background:#eef2f4;overflow:hidden}.fill{height:100%;border-radius:8px;background:var(--blue)}dl{display:grid;grid-template-columns:minmax(100px,1fr) minmax(90px,1.6fr);gap:8px 18px;font-size:14px}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;line-height:1.5;padding:15px;background:#f5f7f8;border-radius:8px;max-height:420px;overflow:auto}details{margin-top:13px}summary{cursor:pointer;color:var(--blue);font-size:14px}.table-wrap{overflow-x:auto;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);white-space:nowrap}th{background:#f3f7f8;font-weight:600}ul,ol{padding-left:22px}li{margin:7px 0}.link{color:var(--blue)}footer{font-size:13px;color:var(--muted);margin:28px 3px}.empty{padding:25px;background:#f3f7f8;border-radius:10px}
@media(max-width:800px){main{padding:16px 12px 35px}section{padding:20px 15px;border-radius:13px}.grid{grid-template-columns:1fr 1fr}.controls,.scene-grid{grid-template-columns:1fr}h2{font-size:22px}.formula{font-size:14px}dl{grid-template-columns:1fr 1fr}.figure{border:1px solid #edf1f3}.table-wrap{margin-left:-4px;margin-right:-4px}}
@media(max-width:470px){.grid{grid-template-columns:1fr}.card{padding:14px}header{padding-top:8px}.eyebrow{font-size:11px}}
</style></head><body><main>
<header><div class="eyebrow">Исследование · relative_episode_v1</div><h1>Что именно мы называем<br>откатом и продолжением</h1>
<p>Таргет описывает оставшийся путь относительно известного движения. Здесь можно закрыть будущее, прочитать состояние и прогноз, затем проверить исход на том же участке.</p>
<nav><a href="#scenes">Сцены</a><a href="#meaning">Смысловые слои</a><a href="#target">Предмет прогноза</a><a href="#loss">Custom loss</a><a href="#results">Результаты</a><a href="#checks">Проверки</a></nav></header>
<section id="summary"><h2>Что проверено этим запуском</h2><div id="summary-content"></div><p class="muted">Исследовательский прогноз не содержит обученной торговой политики. Прибыль, исполнение и капитал требуют отдельной проверки.</p></section>
<section id="scenes"><h2>Сначала доступное прошлое</h2>
<p>Сцены показаны в порядке, переданном исследованием. Будущий исход не используется для сортировки или фильтра сцены. Синтетические примеры проверяют определение; в рыночные метрики они не входят.</p>
<div class="controls"><div><label for="scene-select">Эпизод</label><select id="scene-select"></select></div><div><label for="model-select">Прогноз модели</label><select id="model-select"></select></div></div>
<div id="scene-labels"></div><p id="scene-description" class="caption"></p>
<label class="switch"><input id="reveal" type="checkbox">Открыть последующий путь и таргет</label>
<img id="scene-image" class="figure" alt="Ценовой эпизод, доступное прошлое и фиксированные границы">
<p class="caption">В закрытом виде масштаб оси вычислен только из прошлого и зафиксированных границ. После открытия ось может расшириться, чтобы вместить весь последующий путь. Для рыночных сцен линия может быть прорежена для просмотра; расчёт таргета использует исходные наблюдения.</p>
<div class="scene-grid"><div class="detail"><h3>Известно в момент прогноза</h3><dl id="known"></dl><details><summary>Контекст, расписание и доступность MBO</summary><pre id="context"></pre></details></div>
<div class="detail"><h3>Прогноз до появления исхода</h3><div id="forecast"></div></div>
<div id="actual" class="detail" hidden><h3>Проверяемый будущий исход</h3><dl id="target-values"></dl><details><summary>Полная запись таргета</summary><pre id="target-json"></pre></details></div></div>
<div class="notice">Глобальные признаки MBO описывают наблюдавшийся поток и книгу. Они сами по себе не являются свидетельством защиты именно этой ценовой области или намерения участника. Расписание сессий задаёт часовой контекст; поведенческий режим проверяется отдельно. Новости не используются.</div></section>
<section id="meaning"><h2>Смысловые слои и правила их соединения</h2>
<p>Немистическая дисциплина, предложенная через «Сефер Йецира», здесь используется как правило построения описания: элемент имеет определённый смысл, допустимые связи и проверяемое следствие. Историческая интерпретация текста и рыночная причинность этим не утверждаются.</p>
<div class="grid"><div class="card"><div class="layer">01 · ИСТОЧНИК</div><h3>Наблюдение</h3><p>Цена, события MBO, доступное время, качество покрытия. Пропуск остаётся пропуском.</p></div>
<div class="card"><div class="layer">02 · КООРДИНАТЫ</div><h3>Движение и его масштаб</h3><p>Начало, известный край, направление, амплитуда A. Измерения выпускаются только после их наблюдаемого формирования.</p></div>
<div class="card"><div class="layer">03 · СОСТОЯНИЕ</div><h3>Текущая фаза</h3><p>Отход от известного края меньше 15% A или достиг этого порога. Направление следующего движения и «успешный откат» пока не известны.</p></div>
<div class="card"><div class="layer">04 · ГИПОТЕЗА И Y</div><h3>Следующий путь</h3><p>Какая граница раньше; когда; какой дополнительный масштаб достигнут за заданный срок.</p></div>
<div class="card"><div class="layer">05 · МОДЕЛЬ</div><h3>Неопределённость</h3><p>Согласованное распределение допустимых исходов. Свежие завершённые эпизоды могут уточнять оценки.</p></div>
<div class="card"><div class="layer">06 · ДЕЙСТВИЕ</div><h3>Отдельная задача</h3><p>Позиция, стоимость, ограничения риска и исполнение. Этот запуск торговую политику не обучает.</p></div></div>
<p>Сходство с дисциплинированным техническим анализом можно проверить по адресности: относительно какого движения сказано «откат», что уже произошло, где гипотеза становится неверной и к какому сроку её проверяют. Подтверждение этих свойств ещё не доказывает полезность прогноза.</p></section>
<section id="target"><h2>Будущее относительно зафиксированного прошлого</h2>
<p>Пусть q₀ означает цену в момент прогноза, E означает известный край, A означает амплитуду опорного движения, s ∈ {−1, +1} означает его направление. Все четыре значения фиксируются до просмотра будущего.</p>
<div class="formula">D = max(0, max за срок H [s · (q₀ − q(t)) / A])
U = max(0, max за срок H [s · (q(t) − E) / A])
DEEP: s · (q₀ − q(t)) / A ≥ 0,25
EXTEND: s · (q(t) − E) / A ≥ 0,25</div>
<p>D измеряет новое встречное движение от текущей цены. U измеряет продвижение за прежний край. Уже состоявшаяся часть отката в D не включается. Первое событие хранится отдельно от максимальных D и U за весь срок: оба движения могут случиться в одном эпизоде.</p>
<p>Фазы DRIVE и COUNTER означают текущий отход от известного края относительно амплитуды наблюдаемого движения: меньше 15% A либо не меньше 15% A. Это зафиксированное правило описания. DRIVE не доказывает продолжающийся тренд; COUNTER может закончиться восстановлением, углублением или задержкой.</p>
<p>При уже начавшемся встречном ходе граница EXTEND находится дальше от текущей цены. Например, после отхода на 0,2 A расстояние до DEEP равно 0,25 A, а до EXTEND равно 0,45 A. Поэтому повышенная частота DEEP сама по себе не доказывает предсказания направления. Сравнение с частотами и моделью геометрии проверяет, добавилось ли знание сверх этой асимметрии.</p>
<div class="grid"><div class="card"><h3>Порядок</h3><p>DEEP первым, EXTEND первым или NONE: за срок ни одна граница не достигнута.</p></div><div class="card"><h3>Масштаб</h3><p>Четыре интервала для безразмерных D и U, границы 0,25 / 0,75 / 1,5. Это измерительная сетка, рыночное преимущество границ не предполагается.</p></div><div class="card"><h3>Время</h3><p>Три интервала первого события: до 0,2 H, до 0,6 H, до H. NONE не получает фиктивного времени события.</p></div></div>
<p>73 допустимых состояния: 1 для NONE, 36 для DEEP и 36 для EXTEND. Если первым было углубление, D не может остаться ниже 0,25. Если первым было продолжение, U не может остаться ниже 0,25. Неизвестный исход не относится к NONE.</p></section>
<section id="loss"><h2>Что поощряет функция потерь</h2><div class="formula" id="loss-formula"></div>
<p>NLL полного состояния проверяет совместимость порядка, времени и масштаба. NLL события и времени сохраняет значимость ближайшего разрешения. RPS глубины и продолжения усредняет квадратичную ошибку CDF на трёх границах. Ошибка на соседний диапазон затрагивает меньше границ, чем уверенная ошибка через несколько диапазонов.</p>
<p>Прогноз строится на допустимых состояниях; маргинальные распределения получаются суммированием их вероятностей. Лосс не содержит equity, направления сделки или размера ставки. Веса частей зафиксированы протоколом запуска.</p>
<div id="loss-diagram">__LOSS_FIGURE__</div>__LOSS_TABLE__<details><summary>Записи диагностики функции потерь</summary><pre id="loss-json"></pre></details></section>
<section id="results"><h2>Что модель различила на проверочных участках</h2>
<p>Меньшее значение loss означает более точное вероятностное описание указанного будущего на данном блоке. Дополнительную сложность стоит оправдывать улучшением относительно простых прогнозов на тех же эпизодах.</p>
__METRICS_FIGURE____METRICS_TABLE__<p class="caption">Таблица отражает предоставленные результаты. Если подбор вариантов уже использовал эти даты, они остаются исследовательскими; новое подтверждение потребует ещё не использованного участка.</p></section>
__EXTRA_SECTIONS__<section id="checks"><h2>Семантические и причинные проверки</h2><ul>
<li>Состояние фазы получается из доступного прошлого; название исхода появляется после завершения проверки.</li>
<li>Изменение будущего не должно менять прошлое описание, A, границы или текущий прогноз.</li>
<li>Одинаковые будущие максимум и минимум при разном порядке пересечений дают разные события.</li>
<li>Будущий масштаб отсчитывается по зафиксированным координатам, без награды за уже случившийся откат.</li>
<li>Обновление модели допускает только созревшие таргеты; зависимые эпизоды нельзя считать независимыми повторами.</li>
<li>Доступность MBO, календарная сессия и наблюдаемое поведение остаются разными характеристиками.</li></ul>
<p class="caption">Ниже находятся фактически переданные результаты проверок. Перечень требований выше сам по себе не является отметкой об их прохождении.</p>
<pre id="checks-json"></pre><details><summary>Протокол запуска</summary><pre id="protocol-json"></pre></details></section>
<footer>Локальный отчёт. Исходные числовые записи: <a class="link" href="report_data.json">report_data.json</a>. Рисунки сохраняются рядом в figures/. Синтетические примеры служат проверкой определения.<p>__UI_QA_NOTE__</p></footer>
</main><script id="report-data" type="application/json">__DATA__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('report-data').textContent);
const $=id=>document.getElementById(id), names={NONE:'Ни одна граница',DEEP:'Углубление первым',EXTEND:'Продолжение первым'}, phases={drive:'Отход от края < 15% A',counter:'Отход от края ≥ 15% A'};
function fmt(v,d=3){return typeof v==='number'&&Number.isFinite(v)?v.toFixed(d):v==null?'нет данных':String(v)}
function json(id,value){$(id).textContent=JSON.stringify(value??{},null,2)}
function dl(id,rows){const el=$(id);el.replaceChildren();for(const [label,value] of rows){let dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=value;el.append(dt,dd)}}
function bar(label,value,color){const box=document.createElement('div'),title=document.createElement('div'),track=document.createElement('div'),fill=document.createElement('div');title.className='bar-label';const l=document.createElement('span'),v=document.createElement('span');l.textContent=label;v.textContent=typeof value==='number'?(100*value).toFixed(1)+'%':'нет данных';title.append(l,v);track.className='track';fill.className='fill';fill.style.width=Math.max(0,Math.min(100,100*(value||0)))+'%';if(color)fill.style.background=color;track.append(fill);box.append(title,track);return box}
function renderForecast(scene){const out=$('forecast');out.replaceChildren();const model=$('model-select').value,p=scene.predictions?.[model];if(!p){const x=document.createElement('p');x.className='muted';x.textContent=scene.synthetic?'Синтетическая проверка определения. Обученная модель к этому примеру не применялась.':'Прогноз для этой сцены не передан.';out.append(x);return}
const bars=document.createElement('div');bars.className='bars';for(const k of ['NONE','DEEP','EXTEND'])bars.append(bar(names[k],p.event_probs?.[k],{NONE:'#82909a',DEEP:'#b14a6c',EXTEND:'#418675'}[k]));out.append(bars);
for(const [key,label]of[['depth_cdf','Глубина D'],['extension_cdf','Продолжение U']]){const c=p[key];if(Array.isArray(c)){const para=document.createElement('p');para.className='caption';para.textContent=label+': P(< 0,25 / 0,75 / 1,5) = '+c.map(v=>(100*v).toFixed(1)+'%').join(' / ');out.append(para)}}
const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');summary.textContent='Полная запись прогноза';pre.textContent=JSON.stringify(p,null,2);details.append(summary,pre);out.append(details)}
function renderScene(reset=false){const scene=data.scenes[Number($('scene-select').value)];if(!scene)return;if(reset)$('reveal').checked=false;const reveal=$('reveal').checked;const label=$('scene-labels');label.replaceChildren();for(const text of [scene.synthetic?'Синтетика':scene.date??'Дата не задана',phases[scene.phase]??scene.phase,'Масштаб '+scene.scale]){const span=document.createElement('span');span.className='pill'+(scene.synthetic?' synthetic':'');span.textContent=text;label.append(span)}
$('scene-description').textContent=(scene.description??'')+(reveal&&scene.reveal_description?' '+scene.reveal_description:'');$('scene-image').src=reveal?scene.figure_future:scene.figure_past;$('scene-image').alt=(reveal?'Прошлое и последующий путь: ':'Только доступное прошлое: ')+scene.id;
dl('known',[['Направление опорного движения',Number(scene.side)>=0?'Вверх':'Вниз'],['Текущая цена',fmt(scene.origin_price)],['Начало движения',fmt(scene.anchor_price)],['Известный край',fmt(scene.extreme_price)],['Амплитуда A',fmt(scene.A)],['Срок проверки, сек.',fmt(scene.horizon_seconds??scene.horizon??data.protocol.horizon_seconds??300,0)]]);json('context',scene.context);
const t=scene.target??{};$('actual').hidden=!reveal;dl('target-values',[['Исход известен',t.known===false?'Нет':t.known===true?'Да':'Не указано'],['Первое событие',names[t.event]??t.event??'нет данных'],['Время события, сек.',fmt(t.time_seconds)],['Новая глубина, доля A',fmt(t.depth)],['Продолжение за край, доля A',fmt(t.extension)],['Диапазоны D / U',String(t.depth_bin??'?')+' / '+String(t.extension_bin??'?')]]);json('target-json',t);renderForecast(scene)}
function selectScene(){const scene=data.scenes[Number($('scene-select').value)];if(!scene)return;const previous=$('model-select').value,keys=Object.keys(scene.predictions??{});$('model-select').replaceChildren();for(const key of keys){const option=document.createElement('option');option.value=key;option.textContent=key;$('model-select').append(option)}if(!keys.length){const op=document.createElement('option');op.textContent='Прогноз не передан';op.value='';$('model-select').append(op)}if(keys.includes(previous))$('model-select').value=previous;renderScene(true)}
data.scenes.forEach((scene,index)=>{const option=document.createElement('option');option.value=index;option.textContent=(scene.synthetic?'Синтетика · ':scene.date+' · ')+(phases[scene.phase]??scene.phase)+' · '+scene.scale+' · '+scene.id;$('scene-select').append(option)});
$('scene-select').addEventListener('change',selectScene);$('model-select').addEventListener('change',()=>renderScene());$('reveal').addEventListener('change',()=>renderScene());
json('checks-json',data.checks);json('protocol-json',data.protocol);json('loss-json',data.loss_diagnostics);
const weights=data.protocol.loss_weights??{},w=[weights.joint_nll??weights.joint??.25,weights.transition_nll??weights.transition??1,weights.depth_rps??weights.depth??.5,weights.extension_rps??weights.extension??.5];$('loss-formula').textContent='L = '+w[0]+' × NLL(полное состояние)\n  + '+w[1]+' × NLL(событие, время)\n  + '+w[2]+' × RPS(глубина) + '+w[3]+' × RPS(продолжение)';
const summary=$('summary-content');if(typeof data.summary==='string'){summary.textContent=data.summary}else{const conclusions=data.summary?.conclusions??data.summary?.findings; if(Array.isArray(conclusions)){const ul=document.createElement('ul');for(const text of conclusions){const li=document.createElement('li');li.textContent=typeof text==='string'?text:JSON.stringify(text);ul.append(li)}summary.append(ul)}const details=document.createElement('details'),s=document.createElement('summary'),pre=document.createElement('pre');s.textContent='Числовая сводка запуска';pre.textContent=JSON.stringify(data.summary??{},null,2);details.append(s,pre);summary.append(details)}selectScene();
</script></body></html>'''


def build_report(run_dir: str | Path) -> Path:
    """Render report_data.json and return the path to the self-contained HTML UI."""
    run_dir = Path(run_dir)
    source = run_dir / "report_data.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    data.setdefault("protocol", {})
    data.setdefault("summary", {})
    data.setdefault("metrics", [])
    data.setdefault("checks", {})
    data.setdefault("loss_diagnostics", [])
    scenes = [dict(s) for s in data.get("scenes", []) if isinstance(s, dict)]
    # Appended only to explain invariants, never to an empirical metric table.
    existing = {s.get("id") for s in scenes}
    scenes.extend(s for s in _synthetic_scenes() if s["id"] not in existing)
    data["scenes"] = scenes
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _style()
    for i, scene in enumerate(scenes):
        for reveal, suffix in [(False, "past"), (True, "future")]:
            name = f"scene_{i:03d}_{suffix}.png"
            _scene_figure(scene, figures / name, reveal, data["protocol"])
            scene[f"figure_{suffix}"] = f"figures/{name}"
    metrics_path = figures / "metrics.png"
    has_metrics = _metrics_figure(data["metrics"], metrics_path)
    diagnostics_path = figures / "loss_diagnostics.png"
    has_diagnostics = _diagnostics_figure(data["loss_diagnostics"], diagnostics_path)
    columns = [("variant", "Вариант"), ("split", "Блок"), ("horizon", "H, сек."), ("n", "Наблюдений"),
               ("joint_nll", "Полный NLL"), ("transition_nll", "Событие + время NLL"),
               ("depth_rps", "Глубина RPS"), ("extension_rps", "Продолжение RPS"),
               ("structured_loss", "Составной loss")]
    numeric = {key for key, _ in columns[4:]}
    metrics_table = _table(data["metrics"], columns, numeric)
    loss_rows = data["loss_diagnostics"]
    loss_columns = [("name", "Прогноз / случай"), ("joint_nll", "Полный NLL"),
                    ("transition_nll", "Событие + время NLL"), ("depth_rps", "Глубина RPS"),
                    ("extension_rps", "Продолжение RPS"), ("structured_loss", "Составной loss")]
    loss_table = _table(loss_rows, loss_columns, {k for k, _ in loss_columns[1:]}) if loss_rows else ""
    encoded = json.dumps(_clean(data), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    document = (HTML_TEMPLATE.replace("__DATA__", encoded)
                .replace("__METRICS_TABLE__", metrics_table)
                .replace("__EXTRA_SECTIONS__", _extra_sections(data))
                .replace("__UI_QA_NOTE__", html.escape(data.get("report_ui_qa", {}).get("limitation", "Браузерная проверка взаимодействий и мобильной компоновки этим сборщиком не выполняется.")))
                .replace("__LOSS_TABLE__", loss_table)
                .replace("__METRICS_FIGURE__", '<img class="figure" src="figures/metrics.png" alt="Сравнение ошибок моделей">' if has_metrics else "")
                .replace("__LOSS_FIGURE__", '<img class="figure" src="figures/loss_diagnostics.png" alt="Численная проверка функции потерь">' if has_diagnostics else ""))
    result = run_dir / "report.html"
    result.write_text(document, encoding="utf-8")
    (run_dir / "report_render_receipt.json").write_text(json.dumps({
        "report": str(result), "market_scenes": sum(not s.get("synthetic", False) for s in scenes),
        "synthetic_scenes": sum(bool(s.get("synthetic", False)) for s in scenes),
        "price_figures": 2 * len(scenes), "metrics_figure": has_metrics,
        "diagnostics_figure": has_diagnostics,
        "hidden_axis_uses_future": False, "renderer_selects_scenes_by_target": False,
        "future_hidden_by_default": True,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(build_report(parser.parse_args().run_dir))
