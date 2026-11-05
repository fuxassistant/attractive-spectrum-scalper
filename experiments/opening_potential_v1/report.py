"""Inspectable Russian report for the opening-potential experiment.

Reads already-issued predictions and predetermined scenes. It never fits a model,
selects a scene by an outcome, or chooses an action using a realized reward.
The hidden-future chart limits depend only on the past and frozen geometry.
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
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


COLORS = ["#206d94", "#448b69", "#b65e40", "#92598d"]
EVENT_LABELS = ["TAKE ≤ 60 с", "TAKE 60–180 с", "TAKE 180–300 с", "STOP ≤ 60 с", "STOP 60–180 с", "STOP 180–300 с", "До конца окна"]
MODEL_LABELS = {
    "geometry": "Геометрия и активность",
    "profile": "Геометрия + профиль ценовых мест",
    "ordered": "Геометрия + профиль + порядок посещений",
    "place_profile": "Добавлен профиль ценовых мест",
    "place_order": "Добавлен порядок посещений",
    "sequence": "Профиль + порядок посещений · основной вариант",
    "mbo": "Порядок посещений + общий контекст MBO",
    "sequence_recent2": "Основной вариант + поправка последних двух дат",
    "sequence_static_cal": "Основной вариант + замороженная поправка",
    "frequency": "Частоты исходов · контроль",
    "analogue_geometry": "Дополнение · целые пути по геометрии",
    "analogue_place": "Дополнение · целые пути с памятью места",
    "analogue_hot": "Дополнение · целые пути с недавним опытом",
    "base": "Базовая модель",
    "full": "Все выбранные признаки",
}
FIELD_LABELS = {
    "variant": "Модель", "control": "Правило", "split": "Выборка", "days": "Даты",
    "origins": "Возможности", "unknown_actions": "Неизвестные пути",
    "path_score": "Score пути ↓", "joint_nll": "NLL события и времени ↓",
    "event_nll": "NLL события ↓", "time_rps": "RPS времени ↓",
    "conditional_take_stop_nll": "TAKE или STOP при пересечении ↓",
    "retention_nll": "NLL судьбы +1R ↓", "clean_q_mse": "MSE результата без издержек ↓",
    "economic_q_mse": "MSE результата после издержек ↓", "selected": "Выбрано",
    "filled": "Исполнено", "unresolved": "Неразрешено", "complete_replay": "Полный replay",
    "economic_total_usd_oz": "Сумма после издержек, $/oz",
    "economic_mean_R": "Среднее после издержек, R", "clean_total_usd_oz": "Сумма без издержек, $/oz",
    "max_realized_drawdown_usd_oz": "Просадка закрытых результатов, $/oz",
    "positive_days": "Положительные даты", "decision_rows": "Решения", "left": "Левая модель",
    "right": "Правая модель", "metric": "Мера", "mean": "Средняя разница",
    "ci_low": "Низ интервала", "ci_high": "Верх интервала",
    "action_predicted_clean_mean_R": "Чистый прогноз, среднее R",
    "clean_mean_R": "Чистый факт, среднее R", "economic_unresolved": "Неизвестное исполнение",
}


def _num(value: Any, default: float = math.nan) -> float:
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
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _fmt(value: Any, digits: int = 3) -> str:
    number = _num(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "нет данных"


def _pick(row: dict, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return default


def _points(rows: Any) -> tuple[np.ndarray, np.ndarray]:
    result = []
    for row in rows or []:
        if isinstance(row, dict):
            t, price = _num(row.get("seconds")), _num(row.get("price"))
        else:
            t, price = (_num(v) for v in row[:2])
        if math.isfinite(t):
            result.append((t, price))
    result.sort(key=lambda x: x[0])
    if not result:
        return np.array([]), np.array([])
    return np.array([r[0] for r in result]), np.array([r[1] for r in result])


def _action_name(action: dict) -> str:
    action_id = str(action.get("action_id", ""))
    if action_id.upper() == "WAIT":
        return "WAIT · пропустить"
    title = action.get("label") or action.get("name")
    if title:
        return str(title)
    direction = str(action.get("relative_direction", action_id)).lower()
    if any(s in direction for s in ("continue", "continuation", "extend", "with", "follow")):
        direction = "По направлению прошлого движения"
    elif any(s in direction for s in ("return", "counter", "against", "fade")):
        direction = "Против прошлого движения"
    else:
        direction = action_id
    take = _num(action.get("take_multiple"))
    return direction + (f" · цель {take:g}R" if math.isfinite(take) else "")


def _normalize_actions(scene: dict, rows: pd.DataFrame, predictions: dict, variants: list[str]) -> list[dict]:
    actions = scene.get("actions", [])
    actions = list(actions.values()) if isinstance(actions, dict) else list(actions)
    known = {str(a.get("action_id")): dict(a) for a in actions}
    if len(rows):
        for idx, row in rows.iterrows():
            action_id = str(row.get("action_id"))
            action = known.setdefault(action_id, {"action_id": action_id})
            for key in ("physical_side", "take_multiple", "risk_per_oz", "relative_direction", "clean_event", "economic_event", "clean_exit_s", "economic_exit_s"):
                if key in row and key not in action:
                    action[key] = _clean(row[key])
            action.setdefault("take_multiple", _pick(row, "take_R"))
            if row.get("clean_action_event") is not None:
                action["clean_event"] = row.get("clean_action_event")
            # Canonical fields can also be explicitly supplied by scenes.json.
            action.setdefault("actual_clean", _pick(row, "clean_reward_R", "clean_reward_r", "clean_reward", "reward_clean", "q_clean", "y_clean"))
            action.setdefault("actual_econ", _pick(row, "economic_reward_R", "economic_reward_r", "economic_reward", "reward_economic", "q_economic", "y_economic"))
            action.setdefault("clean_exit_s", _pick(row, "clean_event_seconds"))
            by_model = action.setdefault("predictions", {})
            for variant in variants:
                vals = by_model.setdefault(variant, {})
                for target, suffix in (("pred_clean", "q_clean"), ("pred_econ", "q_economic"), ("path_prob", "path"), ("retention_prob", "retention")):
                    key = variant + "__" + suffix
                    if key in predictions:
                        vals.setdefault(target, _clean(predictions[key][idx]))
    result = list(known.values())
    for action in result:
        action["label"] = _action_name(action)
        if not action.get("predictions"):
            variant = str(action.get("variant", variants[0] if variants else "model"))
            action["predictions"] = {variant: {k: action.get(k) for k in ("pred_clean", "pred_econ", "path_prob", "retention_prob")}}
    if not any(str(a.get("action_id")).upper() == "WAIT" for a in result):
        result.append({"action_id": "WAIT", "label": "WAIT · пропустить", "physical_side": 0, "actual_clean": 0, "actual_econ": 0, "predictions": {v: {"pred_clean": 0, "pred_econ": 0} for v in variants}})
    return result


def _normalize_scene(scene: dict, observations: pd.DataFrame, predictions: dict, variants: list[str]) -> dict:
    s = dict(scene)
    s["price_past"] = s.get("price_past", s.get("past", []))
    s["price_future"] = s.get("price_future", s.get("future", []))
    s["risk"] = _pick(s, "risk", "risk_per_oz", default=1)
    s["area_low"] = _pick(s, "area_low", default=_num(s.get("origin_price")) - _num(s["risk"], 1))
    s["area_high"] = _pick(s, "area_high", default=_num(s.get("origin_price")) + _num(s["risk"], 1))
    rows = observations.iloc[0:0]
    if "origin_id" in observations and "origin_id" in s:
        rows = observations.loc[observations.origin_id.astype(str) == str(s["origin_id"])]
    s["actions"] = _normalize_actions(s, rows, predictions, variants)
    s["memory"] = s.get("memory", s.get("features", {}))
    if not s["memory"] and len(rows):
        s["memory"] = {k: _clean(rows.iloc[0][k]) for k in rows if k.startswith("x_place_")}
    if not s.get("origin_bid") and len(rows) and "origin_bid" in rows:
        s["origin_bid"] = _clean(rows.iloc[0].origin_bid)
    s["price_profile"] = s.get("price_profile", s.get("profile", []))
    s["selection_ru"] = ("Дополнительный пример: одно из первых опубликованных решений OPEN основной модели sequence, с интервалом между примерами не менее часа. Отбор по известному прогнозу и времени решения, без использования результата." if "First two issued primary OPEN" in str(s.get("selection", "")) else "Исходная сцена: выбор по фазе, идентификатору или заранее заданному времени, без отбора по будущему результату.")
    if isinstance(s["price_profile"], list):
        prices = [_num(r.get("price")) for r in s["price_profile"]]
        if len(set(prices)) != len(prices):
            raise ValueError(f"Duplicate price-profile addresses in scene {s.get('origin_id')}")
    return _clean(s)


def _past_limits(scene: dict) -> tuple[float, float]:
    _, values = _points(scene.get("price_past", []))
    frozen = [scene.get(k) for k in ("origin_price", "anchor_price", "extreme_price", "area_low", "area_high")]
    values = np.r_[values, [_num(v) for v in frozen]]
    values = values[np.isfinite(values)]
    if not len(values):
        return 0, 1
    lo, hi = float(values.min()), float(values.max())
    pad = max((hi - lo) * .12, _num(scene.get("risk"), 1) * .2, .1)
    return lo - pad, hi + pad


def _style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.facecolor": "white", "figure.facecolor": "white", "text.color": "#263e4b", "axes.labelcolor": "#263e4b"})


def _scene_figure(scene: dict, dest: Path, reveal: bool, variant: str) -> None:
    past_t, past_p = _points(scene.get("price_past", []))
    mask = past_t <= 0
    past_t, past_p = past_t[mask], past_p[mask]
    fut_t, fut_p = _points(scene.get("price_future", []))
    bid_t, bid_p = _points(scene.get("bid_future", []))
    origin, risk = _num(scene.get("origin_price"), 0), _num(scene.get("risk"), 1)
    if risk <= 0:
        risk = 1
    fig = plt.figure(figsize=(13.6, 9.4))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.6, 1.5, .9], width_ratios=[1, 3.2], hspace=.5, wspace=.3)
    axp, ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    axeq, axtext = fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, :])
    axtext.axis("off")
    limits = _past_limits(scene)
    profile = scene.get("price_profile", [])
    if isinstance(profile, list) and profile:
        prices = [_num(row.get("price")) for row in profile]
        dwell = [_num(_pick(row, "seconds", "dwell_s", "dwell_seconds"), 0) for row in profile]
        finite = np.array(prices)[np.isfinite(prices)]
        height = float(np.median(np.diff(np.unique(finite)))) * .85 if len(np.unique(finite)) > 1 else risk * .1
        axp.barh(prices, np.array(dwell) / 60, height=height, color="#abc8c0")
        axp.set_xlabel("Наблюдённые минуты midpoint")
        axp.set_title("Время по ценовым областям", fontsize=10)
    else:
        axp.text(.5, .5, "Точный профиль\nне сохранён\nдля этой сцены", ha="center", va="center", transform=axp.transAxes)
        axp.set_title("Память ценового места", fontsize=10)
    axp.set_ylim(*limits)
    ax.plot(past_t / 60, past_p, color="#263e4b", linewidth=1.25, label="Наблюдённое прошлое")
    for level, label, color in ((scene.get("anchor_price"), "Начало прошлого движения", "#b08548"), (scene.get("extreme_price"), "Известный край", "#8a7398")):
        value = _num(level)
        if math.isfinite(value):
            ax.axhline(value, color=color, alpha=.7, linestyle=":", label=label)
    ax.axhspan(_num(scene.get("area_low"), origin), _num(scene.get("area_high"), origin), color="#629b88", alpha=.13, label="Область, зафиксированная сейчас")
    ax.axvline(0, color="#73828c", linestyle="--")
    ax.scatter([0], [origin], color="#263e4b", s=25, zorder=5)
    if reveal and len(fut_t):
        ax.plot(fut_t / 60, fut_p, color="#c46e42", linewidth=1.25, label="Раскрытое будущее")
        future_finite = fut_p[np.isfinite(fut_p)]
        if len(future_finite):
            ax.set_ylim(min(limits[0], float(future_finite.min()) - risk * .1), max(limits[1], float(future_finite.max()) + risk * .1))
    else:
        ax.set_ylim(*limits)
        ax.text(.99, .97, "Будущее скрыто. Масштаб оси рассчитан по прошлому.", va="top", ha="right", transform=ax.transAxes, fontsize=8, color="#657782")
    ax.set_xlim(min(float(past_t.min() / 60) if len(past_t) else -30, -1), 5)
    axp.set_ylim(*ax.get_ylim())
    if isinstance(profile, list) and profile:
        asked = [_num(r.get("price")) for r in profile]
        asked = [v for v in asked if math.isfinite(v)]
        if asked:
            lower, upper = axp.get_ylim()
            for left, right in ((lower, min(asked) - .5), (max(asked) + .5, upper)):
                if right > left:
                    axp.axhspan(left, right, color="#e7ebea", zorder=0)
                    if (right - left) / (upper - lower) > .08:
                        axp.text(.5, ((left + right) / 2 - lower) / (upper - lower), "Профиль здесь\nне запрошен", ha="center", va="center", transform=axp.transAxes, fontsize=8, color="#687c85")
    ax.set_xlabel("Минуты относительно решения")
    ax.set_ylabel("Цена, $/oz")
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    ax.grid(alpha=.15)
    ax.set_title("Цена и геометрия, доступные в момент решения", fontsize=11)
    actions = [a for a in scene.get("actions", []) if str(a.get("action_id")).upper() != "WAIT"]
    if reveal:
        axeq.axhline(0, color="#91a0a7", linewidth=.8)
        axeq.axhline(-1, color="#b65e40", linestyle="--", alpha=.65, label="STOP −1R")
        for take in sorted({_num(a.get("take_multiple"), 1) for a in actions}):
            axeq.axhline(take, color="#448b69", linestyle=":", alpha=.6, label=f"TAKE +{take:g}R")
        for j, action in enumerate(actions):
            side = _num(action.get("physical_side"), 0)
            if len(bid_t) and math.isfinite(_num(scene.get("origin_bid"))):
                et, eq = bid_t, side * (bid_p - _num(scene.get("origin_bid"))) / risk
                source = "bid"
            else:
                et, eq = fut_t, side * (fut_p - origin) / risk
                source = "mid, справочно"
            axeq.plot(et, eq, color=COLORS[j % len(COLORS)], alpha=.8, linewidth=1.25, linestyle="-" if j % 2 == 0 else "--", label=f"{action.get('label', '')} · {source}")
            exit_s = _num(action.get("clean_exit_s"))
            reward = _num(action.get("actual_clean"))
            if math.isfinite(exit_s) and math.isfinite(reward):
                axeq.scatter([exit_s], [reward], color=COLORS[j % len(COLORS)], s=30, zorder=5)
        axeq.set_xlim(0, 300)
        axeq.set_xlabel("Секунды после открытия")
        axeq.set_ylabel("Результат в единицах R")
        axeq.set_title("Полный будущий путь при удержании; точки обозначают фактическую остановку", fontsize=11)
        if actions:
            axeq.legend(loc="lower left", fontsize=7, ncol=2)
    else:
        ix = np.arange(len(actions))
        qc = [_num(a.get("predictions", {}).get(variant, {}).get("pred_clean")) for a in actions]
        qe = [_num(a.get("predictions", {}).get(variant, {}).get("pred_econ")) for a in actions]
        axeq.barh(ix - .17, qc, height=.3, color="#57947b", label="Средний результат без издержек")
        axeq.barh(ix + .17, qe, height=.3, color="#b77556", label="Средний результат после издержек")
        axeq.axvline(0, color="#667b86", linewidth=1)
        short_labels = [("По движению" if "continuation" in str(a.get("action_id")) else "Против движения") + f" · {_num(a.get('take_multiple'), 1):g}R" for a in actions]
        axeq.set_yticks(ix, short_labels, fontsize=9)
        axeq.invert_yaxis()
        axeq.set_xlabel("Ожидаемый результат, R; WAIT = 0R")
        axeq.set_title("Оценка среднего результата каждого действия; будущий путь ещё скрыт", fontsize=11)
        axeq.legend(loc="lower right", fontsize=8)
    axeq.grid(alpha=.15)
    lines = ["Действие                                    Прогноз без издержек / после издержек" + ("       Реализовано" if reveal else "")]
    for action in actions:
        pred = action.get("predictions", {}).get(variant, {})
        line = f"{action.get('label', '')}: {_fmt(pred.get('pred_clean'))}R / {_fmt(pred.get('pred_econ'))}R"
        retention = pred.get("retention_prob", [])
        if isinstance(retention, list) and len(retention) == 5:
            hit = 1 - _num(retention[0], 0)
            line += f"; P(+1R) {hit:.0%}"
            if hit > 1e-12:
                line += f", возврат после +1R {sum(retention[3:]) / hit:.0%}"
        if reveal:
            line += f"; факт {_fmt(action.get('actual_clean'))}R / {_fmt(action.get('actual_econ'))}R, {action.get('clean_event', 'исход не сохранён')}; {action.get('economic_status', '')}"
        lines.append(line)
    lines.append("WAIT = 0R. EMPTY = вход не исполнен, экономический результат 0. Полный путь после выхода не является equity закрытой сделки.")
    axtext.text(0, 1, "\n".join(lines), va="top", fontsize=8.5, linespacing=1.5)
    fig.suptitle(f"{scene.get('date', '')} · {scene.get('phase', '')} · {scene.get('origin_id', '')}\n" + ("Будущее раскрыто" if reveal else "Решение по прошлому") + f" · модель {variant}", fontsize=13, y=.99)
    fig.savefig(dest, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _table(rows: Any, empty: str = "Результаты не сохранены.") -> str:
    if isinstance(rows, dict):
        rows = [dict(variant=k, **v) if isinstance(v, dict) else {"name": k, "value": v} for k, v in rows.items()]
    if not isinstance(rows, list) or not rows:
        return "<p>" + html.escape(empty) + "</p>"
    columns = list(dict.fromkeys(k for row in rows if isinstance(row, dict) for k in row))
    result = "<div class='table-scroll'><table><thead><tr>" + "".join("<th title='" + html.escape(str(k)) + "'>" + html.escape(FIELD_LABELS.get(str(k), str(k))) + "</th>" for k in columns) + "</tr></thead><tbody>"
    for row in rows:
        result += "<tr>"
        for col in columns:
            value = row.get(col)
            if isinstance(value, float):
                value = _fmt(value, 5)
            elif isinstance(value, (list, dict)):
                value = json.dumps(_clean(value), ensure_ascii=False)
            result += "<td>" + html.escape(str(value) if value is not None else "—") + "</td>"
        result += "</tr>"
    return result + "</tbody></table></div>"


def _metric_tables(metrics: dict, primary: str) -> tuple[str, str]:
    prediction = metrics.get("prediction_metrics", [])
    policy = metrics.get("policy_metrics", [])
    if not isinstance(prediction, list) or not isinstance(policy, list):
        return _table(prediction), _table(policy)
    pred_columns = ["variant", "days", "origins", "path_score", "conditional_take_stop_nll", "retention_nll", "clean_q_mse", "economic_q_mse"]
    pol_columns = ["variant", "control", "selected", "filled", "unresolved", "economic_total_usd_oz", "clean_total_usd_oz", "max_realized_drawdown_usd_oz"]
    test_pred = [{k: row[k] for k in pred_columns if k in row} for row in prediction if row.get("split") == "test"]
    test_policy = [{k: row[k] for k in pol_columns if k in row} for row in policy if row.get("split") == "test" and (row.get("control") == "model" or row.get("variant") in (primary, "fixed"))]
    pred_html = "<p>Основная таблица: последующая test-часть уже исследованных дат. Меры усредняются по датам; меньше означает лучше. MSE относится к прогнозу среднего результата, остальные меры оценивают вероятности разных исходов.</p>" + _table(test_pred or prediction)
    pred_html += "<details><summary>Все численные результаты, включая validation</summary>" + _table(prediction) + "</details>"
    policy_html = "<p>Модель выбирает действие по ожидаемому результату после издержек и заданному порогу входа. Контроли основной модели используют те же выбранные возможности и размер цели. Строки fixed входят по своему постоянному правилу на общей сетке возможностей. Неразрешённый replay не получает полного итогового результата.</p>" + _table(test_policy or policy)
    policy_html += "<details><summary>Все правила и обе выборки</summary>" + _table(policy) + "</details>"
    return pred_html, policy_html


def _semantic_section(audit: dict) -> str:
    if not audit:
        return ""
    rows, actions = [], []
    for cell in audit.get("cells", []):
        policy = cell.get("actual_policy_decisions", {})
        rows.append({"История": cell.get("title_ru"), "Фаза": cell.get("phase"), "Возможности": cell.get("origins"),
                     "Даты": cell.get("dates"), "Мало поддержки": "да" if cell.get("small_support") else "нет",
                     "Выбрано": policy.get("selected"), "Прогноз выбранных, R": policy.get("known_selected_predicted_economic_mean_R"),
                     "Факт выбранных, R": policy.get("known_selected_observed_economic_mean_R")})
        for name, action in cell.get("actions", {}).items():
            event = action.get("path", {}).get("first_event", {}).get("TAKE", {})
            econ = action.get("economic_value", {})
            actions.append({"История": cell.get("title_ru"), "Фаза": cell.get("phase"), "Действие": name,
                            "P(TAKE), прогноз": event.get("predicted_rate"), "TAKE, частота": event.get("observed_rate"),
                            "После издержек, прогноз R": econ.get("predicted_mean_R"), "После издержек, факт R": econ.get("observed_mean_R")})
    actual = audit.get("actual_policy_decisions", {})
    summary = (f"На последовательной сетке основной вариант выбрал {actual.get('selected', '—')} из {actual.get('decisions', '—')} решений. "
               f"Доля WAIT: {_fmt(100 * _num(actual.get('wait_rate')), 1)}%. "
               f"По выбранным действиям средний прогноз после издержек составил {_fmt(actual.get('known_selected_predicted_economic_mean_R'))}R, "
               f"реализованный средний результат {_fmt(actual.get('known_selected_observed_economic_mean_R'))}R.")
    return ("<section class='panel'><h2>Как различаются истории ценового места</h2>"
            "<p>После основной серии выполнен описательный аудит с фиксированным разделением прошлого. Мало опыта: меньше трёх завершённых подходов. Преимущественно проходы или выходы обратно: не менее двух третей завершённых подходов соответствующего типа. Остальные истории смешанные. Каждая группа разделена на DRIVE и COUNTER; все восемь сочетаний сохранены.</p>"
            "<p>DRIVE: встречный отход от известного края меньше 15% амплитуды движения. COUNTER: отход достиг 15%. Эти определения описывают известное прошлое. Категория истории сама по себе не означает, что сейчас цена подходит к области или находится внутри неё.</p>"
            "<div class='note'>" + html.escape(summary) + "</div>" + _table(rows) +
            "<p class='bounds muted'>Здесь средние взвешены числом наблюдений. Малую поддержку отмечаем при числе возможностей меньше 100 или числе дат меньше 10. Различия могут отражать геометрию, активность и состав дат. По этой таблице не выбирались прибыльные группы или новая торговая политика.</p>"
            "<details><summary>Все четыре действия в каждой группе: прогноз и наблюдение</summary>" + _table(actions) + "</details>"
            "<p><a href='semantic_audit_spec.json'>Правила описательного аудита</a> · <a href='semantic_audit.json'>Все оценки, калибровка и поддержка</a></p></section>")


def _clean_probe_section(probe: dict) -> str:
    if not probe:
        return ""
    source = probe.get("metrics", [])
    columns = ["variant", "control", "selected", "filled", "action_predicted_clean_mean_R", "clean_mean_R", "clean_total_usd_oz", "economic_mean_R", "economic_total_usd_oz", "economic_unresolved"]
    rows = [{k: r[k] for k in columns if k in r} for r in source if r.get("split") == "test" and (r.get("control") == "model" or r.get("variant") == "sequence")]
    original = probe.get("primary_economic_gate_sequence_test_weighting", {})
    weighting = (f"У исходного экономического правила sequence на {original.get('trades', '—')} выбранных действиях "
                 f"чистое среднее равно {_fmt(original.get('clean_mean_R'), 4)}R, "
                 f"а сумма при фиксированной унции {_fmt(original.get('clean_total_usd_oz'), 2)} $/oz. "
                 "Знаки могут различаться: цена каждого R зависит от зафиксированного перед открытием масштаба риска.")
    return ("<section class='panel'><h2>Дополнительная проверка выбора по чистому движению</h2>"
            "<p>После основной серии проверено ещё одно заранее записанное правило: выбирать максимальную сохранённую оценку чистого результата выше 0.05R. Модели и их прогнозы здесь не переобучались. Использованы те же даты, фиксированная сетка и контроли направления.</p>"
            "<p>Чистый результат использует общую bid-координату. Экономический результат получается отдельным replay с BBO, задержкой и комиссией. Среднее R одинаково взвешивает нормированные результаты сделок; сумма $/oz описывает фиксированную унцию и зависит также от размера R.</p><div class='note'>" + html.escape(weighting) + "</div>" + _table(rows) +
            "<details><summary>Все модели, контроли и выборки</summary>" + _table(source) + "</details>"
            "<p><a href='clean_probe_spec.json'>Правило дополнительной проверки</a> · <a href='clean_probe.json'>Все результаты</a>. Это диагностика на уже исследованном периоде, без выбора победившего варианта.</p></section>")


def _analogue_section(metrics: dict, verification: dict) -> str:
    if not metrics:
        return ""
    prediction, policy = _metric_tables(metrics, "analogue_place")
    check = "<p>Проверка согласованности дополнения ещё не приложена к отчёту.</p>"
    if verification:
        coherence = verification.get("coherence", {})
        checked = sum(int(v.get("inequality_comparisons", 0)) for v in coherence.values())
        violations = sum(int(v.get("violations", 0)) for v in coherence.values())
        check = (f"<div class='note'>Проверка дополнения: {checked} сравнений взаимных ограничений вероятностей во всех вариантах; нарушений {violations}. "
                 f"Из сохранённых соседей и весов воспроизведено {verification.get('reconstructed_queries', '—')} прогнозов. "
                 "Согласованность описания сама по себе не означает точность или торговое преимущество.</div>"
                 "<details><summary>Проверка связности и воспроизведения дополнения</summary><pre style='white-space:pre-wrap;font-size:12px'>" + html.escape(json.dumps(_clean(verification), ensure_ascii=False, indent=2)) + "</pre></details>")
    return ("<section class='panel'><h2>Дополнение: оценка из целых исторических путей</h2>"
            "<div class='note'>Эта проверка поставлена после просмотра основной серии на том же исследованном периоде. Основной вариант sequence и его результаты остаются прежними. Дополнение доступно отдельными пунктами в выборе модели.</div>"
            "<p>Соседи выбираются по доступному прошлому. У каждого соседа сохраняются последствия всех четырёх действий на одном и том же будущем пути. Одни веса применяются к результатам, первым пересечениям и судьбе достигнутой прибыли. Так каждый прогноз можно связать с конкретными завершёнными примерами.</p>"
            "<p>Это ограниченная проверка воспроизводимой меры сходства. Близость прошлых картин ещё не доказывает одинаковую причину движения или повторяемость экономического преимущества.</p>"
            "<details open><summary>Качество прогнозов дополнения</summary>" + prediction + "</details>"
            "<details><summary>Выбор действий и контроли дополнения</summary>" + policy + "</details>" + check +
            "<p><a href='analogues_v1/metrics.json'>Метрики дополнения</a> · <a href='analogues_v1/neighbors.parquet'>Соседи и веса</a></p></section>")


def _attach_neighbours(study: Path, scenes: list[dict]) -> None:
    path = study / "analogues_v1" / "neighbors.parquet"
    if not path.exists():
        return
    neighbors = pd.read_parquet(path)
    selected_ids = {str(s.get("origin_id")) for s in scenes}
    neighbors = neighbors.loc[neighbors.origin_id.astype(str).isin(selected_ids)]
    for scene in scenes:
        scene["analogue_neighbors"] = {}
        for record in neighbors.loc[neighbors.origin_id.astype(str).eq(str(scene.get("origin_id")))].to_dict("records"):
            weights = list(record.get("neighbor_weights", []))
            keys = ("neighbor_origin_ids", "neighbor_dates", "neighbor_weights", "neighbor_distances", "neighbor_pools", "neighbor_release_ns")
            arrays = {k: list(record.get(k, [])) for k in keys}
            if any(len(v) != len(weights) for v in arrays.values()):
                raise ValueError("Neighbour receipt arrays do not have identical length")
            order = sorted(range(len(weights)), key=lambda i: -float(weights[i]))[:8]
            rows = [{k.removeprefix("neighbor_"): str(arrays[k][i]) if k == "neighbor_release_ns" else arrays[k][i] for k in keys} for i in order]
            entry = {k: record.get(k) for k in ("prior_phase", "prior_weight", "recent_pool_count", "recent_k", "recent_ess", "hot_used", "issued")}
            entry.update(rows=rows, explicit_count=len(weights), explicit_weight=float(sum(weights)))
            scene["analogue_neighbors"][str(record["variant"])] = _clean(entry)


def _closed_result_figure(study: Path, observations: pd.DataFrame) -> dict:
    trace_path = study / "policy_trace.parquet"
    if not trace_path.exists():
        return {}
    trace = pd.read_parquet(trace_path)
    choices = ["model", "always_LONG", "always_SHORT", "against_leg", "random_side"]
    titles = {"model": "Модель sequence", "always_LONG": "LONG на тех же входах", "always_SHORT": "SHORT на тех же входах", "against_leg": "Против движения", "random_side": "Сторона по фиксированному hash"}
    matched = trace.loc[trace.variant.eq("sequence") & trace.split.eq("test") & trace.selected & trace.control.isin(choices)].copy()
    if not len(matched):
        return {}
    if not matched.economic_status.isin(["COMPLETE", "EMPTY"]).all():
        return {"status": "INCOMPLETE_NO_CURVE", "reason": "At least one primary matched result is unresolved"}
    base = matched.loc[matched.control.eq("model")]
    diagnostic = base.merge(observations[["origin_id", "action_id", "clean_exit_ns"]], on=["origin_id", "action_id"], how="left", validate="one_to_one")
    if diagnostic.clean_reward_R.isna().any() or diagnostic.clean_exit_ns.isna().any():
        return {"status": "INCOMPLETE_NO_CURVE", "reason": "Primary clean result/closing clock missing"}
    fig = plt.figure(figsize=(13.6, 9.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=.42, wspace=.25)
    main = fig.add_subplot(grid[0, :])
    clean_r, clean_usd = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    receipt: dict[str, Any] = {"status": "COMPLETE_KNOWN_MATCHED_CLOSURES", "variant": "sequence", "split": "test", "curves": {}, "figure": "figures/closed_results.png"}
    t0 = int(matched.t_ns.min()) - 1
    for j, control in enumerate(choices):
        all_rows = matched.loc[matched.control.eq(control)]
        rows = all_rows.loc[all_rows.economic_status.eq("COMPLETE")].sort_values(["economic_exit_ns", "t_ns"])
        times = np.r_[t0, rows.economic_exit_ns.to_numpy(np.int64)]
        sums = np.r_[0., rows.economic_reward_usd_oz.cumsum().to_numpy(float)]
        main.step(pd.to_datetime(times, unit="ns", utc=True), sums, where="post", label=f"{titles[control]}: {sums[-1]:+.2f} $/oz", color=["#1f665b", "#c17d48", "#527e9b", "#97759b", "#88968a"][j], linewidth=2 if control == "model" else 1.3)
        receipt["curves"][control] = {"selected": len(all_rows), "filled": len(rows), "empty": int(all_rows.economic_status.eq("EMPTY").sum()), "economic_total_usd_oz": float(sums[-1]), "closing_times_ns": [str(v) for v in times], "cumulative_usd_oz": sums.tolist()}
    main.set_title("Экономические результаты закрытий · фиксированная унция", fontsize=13)
    main.set_ylabel("Накопленный результат, $/oz")
    main.legend(loc="best", fontsize=9, ncol=2)
    diagnostic = diagnostic.sort_values(["clean_exit_ns", "t_ns"])
    times = np.r_[t0, diagnostic.clean_exit_ns.to_numpy(np.int64)]
    for ax, field, title, unit, color in ((clean_r, "clean_reward_R", "Чистые исходы тех же выбранных действий", "Сумма R", "#438b75"), (clean_usd, "clean_reward_usd_oz", "Чистые исходы при фиксированной унции", "Сумма $/oz", "#b67853")):
        sums = np.r_[0., diagnostic[field].cumsum().to_numpy(float)]
        ax.step(pd.to_datetime(times, unit="ns", utc=True), sums, where="post", color=color, linewidth=1.7)
        ax.set_title(title + f"\nИтог {sums[-1]:+.3f} " + ("R" if field.endswith("_R") else "$/oz"), fontsize=11)
        ax.set_ylabel(unit)
        receipt[field] = {"closing_times_ns": [str(v) for v in times], "cumulative": sums.tolist()}
    for ax in (main, clean_r, clean_usd):
        ax.axhline(0, color="#536b76", linewidth=.8)
        ax.grid(alpha=.15)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.set_xlabel("Дата закрытия, UTC")
    fig.suptitle("Последовательные решения на test-датах уже исследованного периода", fontsize=14, y=.99)
    fig.text(.08, .015, "Это кривая закрытых результатов, без переоценки открытой позиции. Нижние панели: диагностическое bid → bid без издержек.\nЧистый R и $/oz могут иметь разный знак: ширина R меняется между открытиями. EMPTY не создаёт экономического закрытия.", fontsize=9, color="#5d717b")
    fig.savefig(study / receipt["figure"], dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return _clean(receipt)


HTML = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Потенциал открытия · машина взаимодействий</title>
<style>
:root{--ink:#223e4b;--muted:#607681;--green:#326f5a;--line:#d8e3e2;--bg:#f2f6f4}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1260px;margin:auto;padding:34px 24px 70px}header{padding:22px 0 28px}h1{font-size:clamp(28px,4vw,45px);line-height:1.12;max-width:1000px;font-weight:650;margin:10px 0 20px}h2{font-size:25px;line-height:1.25;margin:0 0 14px}h3{font-size:18px;margin:0 0 8px}p{margin:8px 0 16px}.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--green)}.lede{max-width:1000px;font-size:20px}.muted,small{color:var(--muted)}.panel{background:#fff;border:1px solid var(--line);border-radius:12px;margin:0 0 22px;padding:24px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.note{background:#f3f7f4;border-left:3px solid #6a9a87;padding:14px 18px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end;margin:20px 0}.controls label{font-size:13px;color:var(--muted);display:flex;flex-direction:column;gap:5px}.controls select,button{font:inherit;border:1px solid #bccfca;border-radius:7px;background:white;color:var(--ink);padding:10px 12px;max-width:100%}button{cursor:pointer;background:#e4f0e9}button:hover{background:#d5e6dc}button[aria-pressed=true]{background:#316d58;color:white}.charts{display:grid;grid-template-columns:1fr 3fr;gap:16px}.chart{width:100%;height:auto;display:block;background:#fbfdfc;border:1px solid #e0e9e6;border-radius:8px}.equity{margin:18px 0}.table-scroll{overflow:auto;max-width:100%;margin:14px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#edf4f0;font-weight:600;white-space:nowrap}td{font-variant-numeric:tabular-nums}.actions td:first-child{min-width:220px}.future{display:none}body.reveal .future{display:table-cell}.future-only{display:none}body.reveal .future-only{display:block}.bars{display:flex;height:15px;min-width:130px;border-radius:3px;overflow:hidden;background:#eee}.bar{min-width:0;display:block}.metrics{font-size:13px}.cardline{display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}.tag{font-size:12px;padding:4px 8px;background:#edf3f0;border-radius:4px}details{border-top:1px solid var(--line);padding:14px 0}summary{cursor:pointer;font-weight:600}a{color:#206d81}.memory{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.memory div{padding:9px 11px;background:#f3f7f5;border-radius:5px;font-size:12px;word-break:break-word}.memory strong{font-size:14px}.bounds{font-size:13px;max-width:1000px}.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted)}.swatch{display:inline-block;width:10px;height:10px;margin-right:5px}code{font-size:12px}footer{font-size:13px;color:var(--muted)}
@media(max-width:760px){main{padding:16px 12px 40px}.panel{padding:16px}.grid{grid-template-columns:1fr}.charts{grid-template-columns:1fr}.charts .profile-wrap{max-width:100%}.memory{grid-template-columns:1fr 1fr}.lede{font-size:17px}th,td{padding:8px}h2{font-size:22px}}
</style></head><body><main>
<header><div class="eyebrow">Исследование · ранее исследованные даты · без новостей</div><h1>Из истории ценового места в потенциал открытия</h1><p class="lede">Машина получает прошлое движение и память области. Каждое допустимое действие задаёт направление, расстояние до выхода и срок. Прогноз описывает результат этого конкретного действия и порядок пересечений его границ.</p><p class="muted">Это первая проверка представления и ранжирования открытий. Положительный прогноз или результат на этих датах ещё не доказывает пригодность для реальной торговли.</p></header>
<section class="panel"><h2>Что получает смысл</h2><div class="grid"><div><h3>Место и история</h3><p>Ценовое место задаётся полосой шириной 1 $/oz, содержащей известный край прошлого движения. Профиль показывает накопленное присутствие, последовательность посещений помогает отличить длительное пребывание от повторных проходов.</p></div><div><h3>Альтернативы открытия</h3><p>Четыре действия относительно прошлого движения и WAIT. Риск R задан до открытия. Отдельно оцениваются результат без издержек и результат в заданной модели исполнения.</p></div><div><h3>Путь после открытия</h3><p>TAKE первым, STOP первым или отсутствие пересечения до срока. Сохраняется полный путь при удержании; он не равен equity сделки после её выхода.</p></div></div><div class="note">Прогноз среднего результата не задаёт единственную будущую траекторию. Полосы здесь зафиксированы в момент решения. Это не динамические Bollinger bands будущего рынка.</div></section>
<section class="panel" id="explorer"><h2>Решение по прошлому, затем проверка будущим</h2><p>Исходные сцены выбраны по доступным признакам и идентификаторам. Два дополнительных примера взяты из первых опубликованных решений OPEN основной модели; будущий результат при отборе не используется. Выбор модели меняет оценки действий. Раскрытие будущего показывает реализацию и не меняет доступную в момент решения информацию.</p><div class="controls"><label>Сцена<select id="scene"></select></label><label>Модель<select id="model"></select></label><button id="reveal" aria-pressed="false">Раскрыть будущее</button></div><p id="model-note" class="note"></p><div class="cardline"><h3 id="scene-title"></h3><span class="tag" id="phase"></span></div><p id="scene-description" class="muted"></p><p id="memory-description" class="note"></p><div class="charts"><div class="profile-wrap"><h3>Время по ценам</h3><svg class="chart" id="profile-chart" viewBox="0 0 300 350" role="img" aria-label="Наблюдённое время midpoint по ценовым областям"></svg></div><div><h3>Цена относительно выбранной области</h3><svg class="chart" id="price-chart" viewBox="0 0 850 350" role="img" aria-label="Прошлая цена, фиксированные уровни и раскрываемое будущее"></svg></div></div><p id="chart-note" class="bounds muted"></p><details open><summary>Последние завершённые взаимодействия с выбранной областью</summary><p class="bounds muted">Вход фиксируется при посещении полосы. Взаимодействие завершается после удаления на 1 $/oz за её край; мелкие выходы остаются внутри одного подхода. Незавершённый текущий подход не получает будущего исхода. Лента поясняет сводки и последние изменения, которые получает модель.</p><div id="visit-ledger" class="table-scroll"></div></details><div class="table-scroll"><table class="actions"><thead><tr><th>Действие</th><th>Оценка без издержек</th><th>Оценка после издержек</th><th>TAKE / STOP / срок</th><th>Судьба достигнутого +1R</th><th class="future">Факт без / после издержек</th><th class="future">Первое событие / исполнение</th></tr></thead><tbody id="actions"></tbody></table></div><p class="bounds muted">Единица результата: R, ценовой риск при фиксированном размере позиции. WAIT имеет результат 0. Таблица показывает условные ожидания, а не гарантированные исходы. Судьба +1R относится к полному 300-секундному пути при удержании, включая время после фактического закрытия. Действие не выбирается по лучшему раскрытому результату. В основной серии предсказатели выхода и полного пути обучены отдельно; их взаимная согласованность пока не обеспечена. В дополнении одинаковые веса применяются к целым историческим путям. Численная диагностика противоречий приведена ниже.</p><div id="analogue-neighbors"></div><div class="future-only equity"><h3>Будущий путь при удержании</h3><svg class="chart" id="equity-chart" viewBox="0 0 1150 320" role="img" aria-label="Будущие пути при удержании и заданные границы выхода"></svg><p id="equity-note" class="bounds muted"></p></div><details><summary>Память и признаки этой сцены</summary><div id="memory" class="memory"></div></details><p><a id="past-png">PNG sequence: только прошлое</a> · <a id="future-png">PNG sequence: с раскрытым будущим</a></p></section>
<section class="panel"><h2>Что проверяет эксперимент</h2><p>Добавляет ли история места информацию к геометрии и активности? Полезен ли порядок посещений сверх суммарного времени? Можно ли преобразовать оценки в воспроизводимый выбор действия с WAIT и сравнить его на тех же возможностях?</p><div class="note">Первичный объект оценки: отдельная возможность открытия. Суммирование перекрывающихся возможностей не является допустимой equity-кривой портфеля. Только явно обозначенный последовательный replay разрешает новое действие с учётом уже открытой позиции.</div><details open><summary>Качество прогнозов</summary>__PREDICTION_METRICS__</details><details open><summary>Правила выбора действий и контроли</summary>__POLICY_METRICS__</details><details><summary>Парные сравнения</summary><p>Разница считается как левая модель минус правая на тех же test-датах. Для этих мер отрицательное значение означает улучшение. Интервалы описывают этот исследовательский период; это не независимая проверка выбранной идеи.</p>__CONTRASTS__</details></section>
<section class="panel"><h2>Границы интерпретации</h2><ul><li>Ранее исследованные даты используются для разработки. Нового независимого периода в этой проверке нет.</li><li>Оценка по общей bid-цене отделяет движение от спреда. Это диагностическая мера; она не описывает реальное открытие LONG по ask. EMPTY означает, что вход по заданному правилу не исполнен; его экономический результат равен нулю. CENSORED означает неизвестный результат.</li><li>R равен половине амплитуды известного движения, но не менее 1 $/oz, с округлением вверх до тика. Срок 300 секунд отсчитывается от решения. Пороги STOP и TAKE относятся к цене; итог после комиссии и задержки может оказаться хуже порога.</li><li>Экономическая мера зависит от явно заданных комиссии, спреда и исполнения. Она не включает собственное влияние на рынок и реакцию других участников.</li><li>Сессионная память строится из доступных наблюдений. Пробелы данных не означают отсутствия торговли. Полный биржевой день не восстанавливается из ограниченного окна.</li><li>MBO в базовом контексте описывает недавнюю общую активность. Это ещё не локальная атрибуция объёма каждому ценовому месту.</li><li>Результат выбранного действия, полный будущий путь при удержании и последовательный результат политики являются отдельными объектами.</li></ul><details><summary>Точный сохранённый протокол</summary><pre id="protocol" style="white-space:pre-wrap;word-break:break-word;font-size:12px"></pre></details><p><a href="metrics.json">Метрики</a> · <a href="protocol.json">Протокол</a> · <a href="report_data.json">Данные отчёта</a> · <a href="observations.parquet">Наблюдения</a></p></section><footer>Все графики строятся из локальных артефактов. Внешние библиотеки и сетевые запросы для просмотра не нужны. Скрытие будущего предназначено для визуального аудита; сам HTML содержит раскрываемые данные.</footer>
</main><script id="report-data" type="application/json">__PAYLOAD__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('report-data').textContent), scenes=data.scenes, colors=['#206d94','#448b69','#b65e40','#92598d'];
const $=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const finite=v=>v!==null&&v!==undefined&&Number.isFinite(Number(v)), num=(v,d=0)=>finite(v)?Number(v):d, fmt=(v,n=3)=>finite(v)?Number(v).toFixed(n):'нет данных';
let revealed=false;
function pts(rows){return (rows||[]).map(r=>Array.isArray(r)?[num(r[0],NaN),num(r[1],NaN)]:[num(r.seconds,NaN),num(r.price,NaN)]).filter(r=>Number.isFinite(r[0]));}
function txt(x,y,t,extra=''){return `<text x="${x}" y="${y}" fill="#5c717c" font-family="system-ui,sans-serif" font-size="12" ${extra}>${esc(t)}</text>`;}
function line(x1,y1,x2,y2,color='#dce6e3',dash=''){return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" ${dash?`stroke-dasharray="${dash}"`:''}/>`;}
function path(points,x,y,color,width=2){let d='',pen=false;for(const [t,p] of points){if(!Number.isFinite(p)){pen=false;continue;}d+=(pen?'L':'M')+x(t).toFixed(2)+','+y(p).toFixed(2);pen=true;}return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}"/>`;}
function range(s){const vals=[...pts(s.price_past).filter(p=>p[0]<=0).map(p=>p[1]),...['origin_price','anchor_price','extreme_price','area_low','area_high'].map(k=>num(s[k],NaN))].filter(Number.isFinite);const lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max((hi-lo)*.12,num(s.risk,1)*.2,.1);return [lo-pad,hi+pad];}
function priceChart(s){let [lo,hi]=range(s);const past=pts(s.price_past).filter(p=>p[0]<=0),future=pts(s.price_future).filter(p=>p[0]>=0);if(revealed){const vals=future.map(p=>p[1]).filter(Number.isFinite);if(vals.length){lo=Math.min(lo,Math.min(...vals)-num(s.risk,1)*.1);hi=Math.max(hi,Math.max(...vals)+num(s.risk,1)*.1);}}
const start=Math.min(-60,...past.map(p=>p[0])),x=t=>66+(t-start)/(300-start)*760,y=p=>302-(p-lo)/(hi-lo)*270;let out='';for(let i=0;i<=5;i++){const p=lo+(hi-lo)*i/5;out+=line(66,y(p),826,y(p))+txt(59,y(p)+4,p.toFixed(2),'text-anchor="end"');}for(const t of [start,Math.max(start,start/2),0,300])out+=txt(x(t),329,(t/60).toFixed(1)+' мин','text-anchor="middle"');
const al=num(s.area_low,num(s.origin_price)),ah=num(s.area_high,num(s.origin_price));out+=`<rect x="66" y="${y(ah)}" width="760" height="${Math.max(1,y(al)-y(ah))}" fill="#87b29c" opacity=".2"/>`;
for(const [key,name,c] of [['anchor_price','Начало','#b08548'],['extreme_price','Край','#8a7398']])if(finite(s[key]))out+=line(66,y(num(s[key])),826,y(num(s[key])),c,'4 4')+txt(72,y(num(s[key]))-5,name);
out+=path(past,x,y,'#263e4b')+line(x(0),24,x(0),302,'#73828c','5 4')+txt(x(0)-6,20,'Решение','text-anchor="end"');if(revealed)out+=path(future,x,y,'#c46e42');else out+=txt(x(0)+8,55,'Будущее скрыто');$('price-chart').innerHTML=out;
const p=Array.isArray(s.price_profile)?s.price_profile:[],xp=v=>70+Math.max(0,v)/Math.max(1,...p.map(r=>num(r.seconds??r.dwell_s??r.dwell_seconds)))*205;let pr='';const [pl,ph]=[lo,hi],yp=v=>302-(v-pl)/(ph-pl)*270;
for(let i=0;i<=4;i++){const v=pl+(ph-pl)*i/4;pr+=line(70,yp(v),278,yp(v))+txt(64,yp(v)+4,v.toFixed(2),'text-anchor="end"');}
if(p.length){const edges=p.map(r=>num(r.price)).sort((a,b)=>a-b);for(const [a,b] of [[pl,edges[0]-.5],[edges.at(-1)+.5,ph]])if(b>a){pr+=`<rect x="70" y="${yp(b)}" width="208" height="${yp(a)-yp(b)}" fill="#e7ebea"/>`;if((b-a)/(ph-pl)>.12)pr+=txt(174,yp((a+b)/2),'Профиль не запрошен','text-anchor="middle"');}const ps=p.map(r=>num(r.price)).sort((a,b)=>a-b),step=ps.length>1?(ps.at(-1)-ps[0])/(ps.length-1):num(s.risk,1)*.1,height=Math.max(2,Math.min(24,step/(ph-pl)*270*.85));for(const r of p){const sec=num(r.seconds??r.dwell_s??r.dwell_seconds);pr+=`<rect x="70" y="${yp(num(r.price))-height/2}" width="${xp(sec)-70}" height="${height}" fill="#86af9f"><title>${esc(r.price)}: ${(sec/60).toFixed(1)} мин; посещения: ${esc(r.visits??'не сохранены')}</title></rect>`;}pr+=txt(70,329,'0')+txt(278,329,(Math.max(...p.map(r=>num(r.seconds??r.dwell_s??r.dwell_seconds)))/60).toFixed(1)+' мин','text-anchor="end"');}
else pr+=txt(150,150,'Профиль не сохранён','text-anchor="middle"')+txt(150,171,'Доступны признаки ниже','text-anchor="middle"');$('profile-chart').innerHTML=pr;$('chart-note').textContent=revealed?'Ценовой график включает раскрытое будущее. Две ценовые оси согласованы; после раскрытия масштаб может расшириться. Сам профиль использует только прошлые наблюдения.':'Будущее скрыто. Обе ценовые оси рассчитаны только по наблюдённому прошлому и зафиксированной геометрии. Профиль: поддержанное время midpoint, текущая дата и до четырёх предыдущих допущенных торговых дат того же контракта; неизвестные интервалы исключены. Линия котировок прорежена с сохранением экстремумов и первых пересечений; исходы вычислены по полному потоку. Серые участки профиля находятся вне запрошенного диапазона цен и не означают нулевое время пребывания.';}
function equityChart(s){const bid=pts(s.bid_future),mid=pts(s.price_future),useBid=bid.length&&finite(s.origin_bid),p=useBid?bid:mid,base=useBid?num(s.origin_bid):num(s.origin_price),risk=num(s.risk,1),aa=s.actions.filter(a=>a.action_id!=='WAIT'),paths=aa.map(a=>p.map(([t,v])=>[t,num(a.physical_side)*(v-base)/risk]));const vals=paths.flat().map(p=>p[1]).filter(Number.isFinite),takes=aa.map(a=>num(a.take_multiple,1)),lo=Math.min(-1.3,...vals),hi=Math.max(1.3,...takes,...vals),x=t=>65+t/300*1060,y=v=>269-(v-lo)/(hi-lo)*230;let out='';for(let i=0;i<=5;i++){const v=lo+(hi-lo)*i/5;out+=line(65,y(v),1125,y(v))+txt(58,y(v)+4,v.toFixed(2)+'R','text-anchor="end"');}out+=line(65,y(-1),1125,y(-1),'#b65e40','5 4')+txt(71,y(-1)-5,'STOP −1R');for(const v of [...new Set(takes)])out+=line(65,y(v),1125,y(v),'#448b69','3 5')+txt(71,y(v)-5,`TAKE +${v}R`);for(let j=0;j<aa.length;j++){out+=path(paths[j],x,y,colors[j%4],1.7);if(finite(aa[j].clean_exit_s)&&finite(aa[j].actual_clean))out+=`<circle cx="${x(num(aa[j].clean_exit_s))}" cy="${y(num(aa[j].actual_clean))}" r="4" fill="${colors[j%4]}"/>`;}
for(const t of [0,60,180,300])out+=txt(x(t),298,t+' с','text-anchor="middle"');$('equity-chart').innerHTML=out;$('equity-note').textContent=(useBid?'Чистая диагностическая шкала: bid → bid. ':'Справочный путь по midpoint; исходный bid не сохранён. ')+'Линия продолжается после первого пересечения и описывает удержание до конца окна. Точки показывают выход, если его время сохранено. Это не реализуемый результат повторного открытия и не equity после закрытия.';}
function retentionHTML(p){if(!Array.isArray(p)||p.length!==5)return 'нет распределения';const hit=1-num(p[0]),back=hit>1e-12?(num(p[3])+num(p[4]))/hit:null,keep=hit>1e-12?(num(p[2])+num(p[4]))/hit:null;return `P(достичь +1R): ${(100*hit).toFixed(1)}%<br><small>Среди достигших: возврат к входу ${back===null?'нет оценки':(100*back).toFixed(1)+'%'}; конец ≥ +0.5R ${keep===null?'нет оценки':(100*keep).toFixed(1)+'%'}</small>`;}
function neighboursHTML(s,variant){const n=s.analogue_neighbors?.[variant];if(!variant.startsWith('analogue_'))return '';if(!n)return '<p>Запись соседей для этой сцены не сохранена.</p>';let out='<details open><summary>Исторические примеры, составляющие прогноз</summary>';out+=`<p class="bounds">Показаны ${n.rows.length} из ${n.explicit_count} явных соседей. Веса являются вкладом в общую смесь и не перенормированы на видимую часть. Общая доля явных соседей ${(100*num(n.explicit_weight)).toFixed(1)}%; базовое распределение фазы ${esc(n.prior_phase)}: ${(100*num(n.prior_weight)).toFixed(1)}%. Одни веса применяются ко всем четырём действиям и видам прогноза.</p>`;if(finite(n.recent_pool_count))out+=`<p class="bounds muted">Недавний доступный опыт: ${fmt(n.recent_pool_count,0)} примеров; эффективная поддержка ${fmt(n.recent_ess,1)}; недавняя часть ${n.hot_used?'использована':'не использована'}.</p>`;out+='<div class="table-scroll"><table><thead><tr><th>Исторический пример</th><th>Дата</th><th>Источник</th><th>Вес в общей смеси</th><th>Расстояние</th></tr></thead><tbody>'+n.rows.map(r=>`<tr><td>${esc(r.origin_ids)}</td><td>${esc(r.dates)}</td><td>${esc(r.pools)}</td><td>${(100*num(r.weights)).toFixed(2)}%</td><td>${fmt(r.distances,3)}</td></tr>`).join('')+'</tbody></table></div><p><a href="analogues_v1/training_bank.json">Состав базового распределения</a> · <a href="analogues_v1/neighbors.parquet">Все соседи и веса</a></p></details>';return out;}
function ledgerHTML(s){const rows=(s.visit_ledger??[]).slice(-8);if(!rows.length)return '<p>Завершённые взаимодействия в сохранённой истории отсутствуют.</p>';const signed=(v,above,below)=>num(v)>0?above:num(v)<0?below:'неизвестно';return '<table><thead><tr><th>Дата</th><th>Завершение до решения</th><th>Подход</th><th>Выход</th><th>Различение</th><th>Внутри области</th><th>Всё взаимодействие</th></tr></thead><tbody>'+rows.map(r=>{const known=num(r.incoming)!==0&&num(r.outgoing)!==0;return `<tr><td>${esc(r.date)}</td><td>${fmt(-num(r.exit_seconds)/3600,2)} ч</td><td>${signed(r.incoming,'снизу','сверху')}</td><td>${signed(r.outgoing,'выше','ниже')}</td><td>${known?(num(r.incoming)===num(r.outgoing)?'сквозной проход':'выход обратно'):'сторона не определена'}</td><td>${fmt(r.dwell_s,1)} с</td><td>${fmt(r.duration_s,1)} с</td></tr>`;}).join('')+'</tbody></table>';}
function memoryDescription(s){const m=s.memory??{},parts=[];for(const [win,label] of [['two','Короткое окно'],['week','Недельное окно']]){const pre='x_place_profile_'+win+'_',ord='x_place_order_'+win+'_';if(finite(m[pre+'mid_dwell_s'])){let text=label+': '+fmt(num(m[pre+'mid_dwell_s'])/60,1)+' мин наблюдённого midpoint в области';if(finite(m[pre+'days']))text+=' за '+fmt(m[pre+'days'],0)+' доступных дат';if(finite(m[ord+'completed']))text+='; '+fmt(m[ord+'completed'],0)+' завершённых подходов';parts.push(text+'.');}}const op='x_place_order_two_';if(finite(m[op+'last_pass'])){let text='Последний завершённый подход: '+(num(m[op+'last_pass'])===1?'сквозной проход':'выход обратно');if(finite(m[op+'last_dwell_s']))text+=', внутри области '+fmt(m[op+'last_dwell_s'],1)+' с';if(finite(m[op+'last_dwell_change_s']))text+='; изменение времени внутри к предыдущему подходу '+(num(m[op+'last_dwell_change_s'])>=0?'+':'')+fmt(m[op+'last_dwell_change_s'],1)+' с';parts.push(text+'.');}return parts.join(' ')||'Описание памяти доступно в списке сохранённых признаков ниже.';}
function render(){const s=scenes[num($('scene').value)],variant=$('model').value;if(!s)return;$('model-note').textContent=variant.startsWith('analogue_')?'Выбрано дополнение с целыми историческими путями. Оно поставлено после основной серии на том же исследованном периоде; это не новая независимая проверка.':'Выбран вариант основной серии. Прогнозы разных действий и полного пути обучены отдельно; ограничения совместной согласованности перечислены ниже.';$('analogue-neighbors').innerHTML=neighboursHTML(s,variant);$('scene-title').textContent=`${s.date??''} · ${s.origin_id??''}`;$('phase').textContent=s.phase??'';$('scene-description').textContent=`Цена ${fmt(s.origin_price,2)}; фиксированный R = ${fmt(s.risk,3)} $/oz; область ${fmt(s.area_low,2)}–${fmt(s.area_high,2)}. ${s.description??''} ${s.selection_ru??''}`;$('memory-description').textContent=memoryDescription(s);$('visit-ledger').innerHTML=ledgerHTML(s);priceChart(s);if(revealed)equityChart(s);
$('actions').innerHTML=s.actions.map((a,j)=>{const v=a.predictions?.[variant]??{},prob=v.path_prob??[],take=prob.length===7?prob.slice(0,3).reduce((s,v)=>s+num(v),0):null,stop=prob.length===7?prob.slice(3,6).reduce((s,v)=>s+num(v),0):null,timeout=prob.length===7?prob[6]:null;const bar=prob.length===7?`<div class="bars" title="TAKE / STOP / срок"><span class="bar" style="width:${100*take}%;background:#448b69"></span><span class="bar" style="width:${100*stop}%;background:#b65e40"></span><span class="bar" style="width:${100*timeout}%;background:#8e9ba3"></span></div><small>${(100*take).toFixed(1)} / ${(100*stop).toFixed(1)} / ${(100*timeout).toFixed(1)}%</small>`:(a.action_id==='WAIT'?'Без позиции':'нет распределения');return `<tr><td><span class="swatch" style="background:${a.action_id==='WAIT'?'#8e9ba3':colors[j%4]}"></span>${esc(a.label)}<br><small>${num(a.physical_side)>0?'LONG':num(a.physical_side)<0?'SHORT':'WAIT'}</small></td><td>${fmt(v.pred_clean)} R</td><td>${fmt(v.pred_econ)} R</td><td>${bar}</td><td>${retentionHTML(v.retention_prob)}</td><td class="future">${fmt(a.actual_clean)} / ${fmt(a.actual_econ)} R</td><td class="future">${esc(a.clean_event??'нет данных')}<br><small>${esc(a.economic_status??'статус не сохранён')}</small></td></tr>`;}).join('');
$('memory').innerHTML=Object.entries(s.memory??{}).map(([k,v])=>`<div>${esc(k)}<br><strong>${typeof v==='number'?fmt(v,4):esc(typeof v==='object'?JSON.stringify(v):v)}</strong></div>`).join('')||'<p>Дополнительные признаки не сохранены.</p>';$('past-png').href=s.png_past;$('future-png').href=s.png_future;}
$('scene').innerHTML=scenes.map((s,i)=>`<option value="${i}">${esc(s.date)} · ${esc(s.phase)} · сцена ${i+1}</option>`).join('');$('model').innerHTML=data.variants.map(v=>`<option value="${esc(v)}">${esc(data.model_labels[v]??v)}</option>`).join('');$('model').value=data.primary_variant;$('protocol').textContent=JSON.stringify(data.protocol,null,2);$('scene').addEventListener('change',()=>{revealed=false;document.body.classList.remove('reveal');$('reveal').setAttribute('aria-pressed','false');$('reveal').textContent='Раскрыть будущее';render();});$('model').addEventListener('change',render);$('reveal').addEventListener('click',()=>{revealed=!revealed;document.body.classList.toggle('reveal',revealed);$('reveal').setAttribute('aria-pressed',String(revealed));$('reveal').textContent=revealed?'Скрыть будущее':'Раскрыть будущее';render();});render();
</script></body></html>'''


def build_report(study: str | Path) -> dict:
    study = Path(study)
    protocol = _load(study / "protocol.json", {})
    metrics = _load(study / "metrics.json", {})
    semantic_audit = _load(study / "semantic_audit.json", {})
    clean_probe = _load(study / "clean_probe.json", {})
    analogue_metrics = _load(study / "analogues_v1" / "metrics.json", {})
    analogue_verification = _load(study / "analogues_v1" / "verification.json", {})
    verification = _load(study / "independent_verification.json", {})
    source = _load(study / "scenes.json", [])
    if isinstance(source, dict):
        scenes = source.get("scenes", source.get("examples", []))
    else:
        scenes = source
    if not scenes:
        raise ValueError("scenes.json must contain predetermined, past-selected scenes")
    observations = pd.read_parquet(study / "observations.parquet") if (study / "observations.parquet").exists() else pd.DataFrame()
    with np.load(study / "predictions.npz", allow_pickle=False) as npz:
        predictions = {k: npz[k] for k in npz.files}
    supplement_path = study / "analogues_v1" / "predictions.npz"
    if supplement_path.exists():
        with np.load(supplement_path, allow_pickle=False) as npz:
            for key in npz.files:
                if key in predictions:
                    raise ValueError(f"Supplement may not overwrite primary predictions: {key}")
                if len(npz[key]) != len(observations):
                    raise ValueError(f"Supplement row count differs from observations: {key}")
                predictions[key] = npz[key]
    variants = list(dict.fromkeys(k.rsplit("__", 1)[0] for k in predictions if k.endswith("__q_clean")))
    if not variants:
        variants = list(dict.fromkeys(v for s in scenes for a in s.get("actions", []) for v in a.get("predictions", {})))
    if not variants:
        raise ValueError("No saved prediction variants")
    scenes = [_normalize_scene(s, observations, predictions, variants) for s in scenes]
    _attach_neighbours(study, scenes)
    _style()
    figure_dir = study / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    closed_results = _closed_result_figure(study, observations)
    primary_variant = protocol.get("primary_variant", protocol.get("config", {}).get("primary_variant", "sequence"))
    if primary_variant not in variants:
        primary_variant = variants[0]
    for i, scene in enumerate(scenes):
        scene["png_past"] = f"figures/scene_{i + 1:02d}_past.png"
        scene["png_future"] = f"figures/scene_{i + 1:02d}_revealed.png"
        _scene_figure(scene, study / scene["png_past"], False, primary_variant)
        _scene_figure(scene, study / scene["png_future"], True, primary_variant)
    payload = _clean({"scenes": scenes, "variants": variants, "primary_variant": primary_variant, "model_labels": MODEL_LABELS, "protocol": protocol, "metrics": metrics, "closed_results": closed_results})
    (study / "report_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pred_table, policy_table = _metric_tables(metrics, primary_variant)
    output = HTML.replace("__PREDICTION_METRICS__", pred_table).replace("__POLICY_METRICS__", policy_table).replace("__CONTRASTS__", _table(metrics.get("contrasts", [])))
    output = output.replace("<section class=\"panel\"><h2>Что проверяет эксперимент</h2>", _semantic_section(semantic_audit) + "<section class=\"panel\"><h2>Что проверяет эксперимент</h2>")
    output = output.replace("<section class=\"panel\"><h2>Границы интерпретации</h2>", _clean_probe_section(clean_probe) + _analogue_section(analogue_metrics, analogue_verification) + "<section class=\"panel\"><h2>Границы интерпретации</h2>")
    if closed_results.get("status") == "COMPLETE_KNOWN_MATCHED_CLOSURES":
        figure = "<h3>Закрытые результаты последовательного выбора</h3><p>Основной вариант и контроли получают одни выбранные возможности и тот же размер цели. Экономические результаты упорядочены по фактическим временам закрытия в replay. Это накопленный результат закрытий; переоценка открытой позиции и потребность в капитале здесь не показаны.</p><a href='figures/closed_results.png'><img src='figures/closed_results.png' alt='Накопленные закрытые результаты основной модели и контролей, а также чистые результаты в R и долларах на унцию' style='width:100%;height:auto'></a>"
        output = output.replace("<summary>Правила выбора действий и контроли</summary>", "<summary>Правила выбора действий и контроли</summary>" + figure)
    cross = [r for r in verification.get("study", {}).get("cross_head_diagnostics", []) if r.get("variant") == primary_variant]
    if cross:
        diagnostic = "<div class='note'><strong>У основной серии с отдельными предсказателями разные действия пока не согласованы совместно.</strong> Внутри каждого вероятностного распределения исходы согласованы, но между отдельно обученными моделями остаются противоречия. Эти числа относятся к основному варианту sequence, а не к дополнению с целыми путями. "
        for row in cross:
            text = ("P(TAKE 1R) превышает вероятность достижения +1R за полное окно" if "fullH" in row.get("constraint", "") else "P(TAKE 2R к сроку) превышает P(TAKE 1R к тому же сроку)")
            diagnostic += html.escape(f"{text}: {row.get('violations')} из {row.get('comparisons')} сравнений; максимальное превышение {_fmt(100 * _num(row.get('maximum_excess')), 2)} п.п. ")
        diagnostic += "<a href='independent_verification.json'>Диагностика независимой проверки</a>.</div>"
        output = output.replace("<h2>Границы интерпретации</h2>", "<h2>Границы интерпретации</h2>" + diagnostic)
    output = output.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    (study / "report.html").write_text(output, encoding="utf-8")
    return {"report": str(study / "report.html"), "scenes": len(scenes), "figures": len(scenes) * 2 + int(closed_results.get("status") == "COMPLETE_KNOWN_MATCHED_CLOSURES"), "variants": variants}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_report(args.study), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
