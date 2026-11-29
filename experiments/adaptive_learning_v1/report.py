"""Russian report for prospective previous/current-day adaptation probes.

The report reads saved scores and update receipts. It does not fit, tune, select
trading entries, or select a winning variant. All figures are local PNG files.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from experiments.relative_episode_v1.loss import STATES, distribution_marginals
from .memory import SessionHistory


LABELS = {
    "frozen_path": "Замороженная модель формы движения",
    "frozen_pool": "Замороженная равная смесь экспертов",
    "cal_previous": "Поправки по группе · предыдущий день",
    "cal_current": "Поправки по группе · текущий день",
    "cal_both": "Поправки по группе · оба дня",
    "conditional_previous": "Условные поправки · предыдущий день",
    "conditional_current": "Условные поправки · текущий день",
    "conditional_both": "Условные поправки · оба дня",
    "mix_previous": "Смесь экспертов · предыдущий день",
    "mix_current": "Смесь экспертов · текущий день",
    "mix_both": "Смесь экспертов · оба дня",
    "conditional_handover": "Условные поправки · передача памяти",
    "conditional_both_shuffled": "Контроль · перемешанные признаки двух дней",
    "cal_validation_frozen": "Поправка на 7 проверочных датах · затем заморожена",
    "mix_validation_frozen": "Смесь на 7 проверочных датах · затем заморожена",
    "cal_expanding": "Поправка · накопленная память текущего участка",
    "cal_both_preserve_event": "Два дня · поправка с сохранением первого события",
    "conditional_both_preserve_event": "Два дня · условная поправка с сохранением первого события",
    "cal_validation_last2_frozen": "Поправка на последних двух validation-датах · заморожена",
    "cal_validation_matched_mass": "Все validation-даты · вес как у последних двух",
    "conditional_both_shuffled_preserve_event": "Перемешанные признаки · первое событие сохранено",
}
SCORES = {
    "structured_loss": "Общий составной score",
    "conditional_transition_nll": "NLL первого направления при состоявшемся событии",
    "transition_nll": "NLL первого события и времени",
    "depth_rps": "RPS дополнительной глубины",
    "extension_rps": "RPS продвижения за край",
    "none_brier": "Brier отсутствия первого события",
}


def label(variant):
    return LABELS.get(str(variant), str(variant))


def base(variant):
    return "frozen_pool" if str(variant).startswith("mix_") else "frozen_path"


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _fmt(value, digits=5):
    try:
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "—"
    except (ValueError, TypeError):
        return "—"


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "text.color": "#263e4b", "axes.labelcolor": "#263e4b",
        "xtick.color": "#526773", "ytick.color": "#526773",
    })


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _day_key(frame):
    return "date" if "date" in frame else "market_day"


def _daily_delta(daily, variant, score):
    key = _day_key(daily)
    target = daily[daily.variant.eq(variant)][[key, score]].rename(columns={score: "adapted"})
    reference = daily[daily.variant.eq(base(variant))][[key, score]].rename(columns={score: "base"})
    result = target.merge(reference, on=key, validate="one_to_one").sort_values(key)
    result["delta"] = result.adapted - result.base
    return result


def _metric_figure(metrics, path):
    variants = [v for v in metrics.variant.unique() if not v.startswith("frozen_")]
    panels = [("structured_loss", "Общий score"),
              ("conditional_transition_nll", "Первое направление"),
              ("transition_nll", "Событие и время"),
              ("depth_rps", "Масштаб глубины")]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, max(5.2, .43 * len(variants) + 1.4)), sharey=True)
    for ax, (score, title) in zip(axes, panels):
        values = []
        for variant in variants:
            a = metrics.loc[metrics.variant.eq(variant), score]
            b = metrics.loc[metrics.variant.eq(base(variant)), score]
            values.append(float(a.iloc[0] - b.iloc[0]) if len(a) and len(b) else np.nan)
        ax.axvline(0, color="#7f8e95", lw=1)
        ax.barh(np.arange(len(variants)), values,
                color=["#397b6c" if x < 0 else "#af5965" for x in values], height=.65)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Изменение ошибки")
        ax.grid(axis="x", alpha=.15)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=9)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    axes[0].set_yticks(np.arange(len(variants)), [label(v) for v in variants], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("25 последующих дат · та же выдача прогнозов · меньше нуля означает улучшение", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))
    _save(fig, path)


def _daily_figure(daily, variant, path):
    fig, axes = plt.subplots(2, 1, figsize=(12.1, 6.8), sharex=True)
    for ax, score in zip(axes, ["structured_loss", "conditional_transition_nll"]):
        rows = _daily_delta(daily, variant, score)
        ax.axhline(0, color="#637985", lw=1)
        ax.bar(np.arange(len(rows)), rows.delta, color=["#397b6c" if x < 0 else "#af5965" for x in rows.delta])
        ax.set_ylabel("Δ ошибки")
        ax.set_title(SCORES[score], fontsize=11, loc="left")
        ax.grid(axis="y", alpha=.15)
    dates = rows[_day_key(rows)].astype(str).tolist()
    axes[-1].set_xticks(np.arange(len(dates)), [d[5:] for d in dates], rotation=60, ha="right")
    axes[-1].set_xlabel("Наблюдаемая дата · каждый столбец сравнивает одни и те же прогнозы")
    fig.suptitle(f"{label(variant)}\nБаза: {label(base(variant))}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    _save(fig, path)


def _support_figure(updates, variant, path):
    rows = updates[updates.variant.eq(variant)].copy()
    if not len(rows) or "snapshot_ns" not in rows:
        return False
    rows = rows.sort_values("snapshot_ns")
    # Plot only one row per update. Some writers repeat fits for shared receipt cells.
    rows = rows.drop_duplicates("snapshot_ns", keep="last")
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(12.1, 6.3), sharex=True)
    previous_field = "weighted_n_previous" if "weighted_n_previous" in rows else "n_previous"
    for name, text, color in [(previous_field, "Вес предыдущей даты", "#5d7895"),
                              ("n_current", "Текущая дата", "#bc8843"),
                              ("effective_n", "Эффективный объём памяти", "#397b6c")]:
        if name in rows:
            axes[0].plot(x, rows[name], label=text, color=color, lw=1.5)
    axes[0].set_ylabel("Эпизоды / эффективное n")
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    axes[0].grid(alpha=.15)
    if variant.startswith("mix_") and all(c in rows for c in ("w_geometry", "w_path", "w_mbo_joint_nll")):
        for col, text, color in [("w_geometry", "Геометрия", "#5d7895"),
                                 ("w_path", "Форма движения", "#397b6c"),
                                 ("w_mbo_joint_nll", "Полный набор, joint NLL", "#bc8843")]:
            axes[1].plot(x, rows[col], label=text, color=color, lw=1.5)
        axes[1].set_ylabel("Вес эксперта")
        axes[1].set_ylim(-.02, 1.02)
        axes[1].legend(frameon=False, ncol=3, fontsize=9)
    elif "theta_norm" in rows:
        axes[1].plot(x, rows.theta_norm, color="#8b657c", label="Норма поправки")
        if "theta_change" in rows:
            axes[1].plot(x, rows.theta_change, color="#bc8843", label="Изменение с прошлого обновления")
        axes[1].set_ylabel("Величина параметров")
        axes[1].legend(frameon=False, fontsize=9)
    else:
        axes[1].text(.5, .5, "Величина параметров не сохранена", transform=axes[1].transAxes, ha="center")
    axes[1].grid(alpha=.15)
    ticks = np.linspace(0, len(rows) - 1, min(14, len(rows)), dtype=int)
    times = pd.to_datetime(rows.snapshot_ns.astype("int64"), utc=True)
    axes[1].set_xticks(ticks, [times.iloc[i].strftime("%m-%d %H:%M") for i in ticks], rotation=60, ha="right")
    axes[1].set_xlabel("Последовательность обновлений, UTC; пропуски дат сжаты, между обновлениями параметры заморожены")
    fig.suptitle(label(variant), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))
    _save(fig, path)
    return True


def _timeline(path):
    fig, ax = plt.subplots(figsize=(12.1, 3.3))
    ax.axhline(0, color="#7c929d", lw=2)
    marks = [(0, "Предыдущая\nнаблюдаемая дата", "#5d7895"),
             (3, "Сегодня: t₀\nвыпущен прогноз", "#294f64"),
             (5, "t₀ + 300 секунд\nответ дозрел", "#bc8843"),
             (7.6, "Ближайшее обновление\nпосле созревания", "#397b6c"),
             (10, "Следующие прогнозы\nс новой поправкой", "#294f64")]
    for i, (x, text, color) in enumerate(marks):
        ax.scatter(x, 0, s=65, color=color, zorder=3)
        ax.text(x, .18 if i % 2 == 0 else -.18, text, ha="center", va="bottom" if i % 2 == 0 else "top", fontsize=10)
    ax.annotate("Ответ входит в память только при release_ns < snapshot_ns", xy=(6.3, -.7), ha="center", fontsize=10)
    ax.set_xlim(-1, 11)
    ax.set_ylim(-.85, .75)
    ax.axis("off")
    fig.suptitle("Память — это уже разрешившиеся вопросы, а не весь текущий день", fontsize=12)
    _save(fig, path)


def _table(frame, columns, labels):
    heads = "".join(f"<th>{html.escape(labels.get(c,c))}</th>" for c in columns)
    rows = []
    for item in frame.to_dict("records"):
        cells = []
        for col in columns:
            value = item.get(col)
            if col == "variant":
                text = label(value)
            elif col in ("n", "days"):
                text = str(int(value)) if pd.notna(value) else "—"
            elif isinstance(value, (float, np.floating)):
                text = _fmt(value)
            else:
                text = str(value) if value is not None else "—"
            cells.append(f"<td>{html.escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return '<div class="table-scroll"><table><thead><tr>' + heads + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def render(study: Path, controls: Path | None = None):
    study = study.resolve()
    metrics = pd.read_csv(study / "metrics.csv")
    daily = pd.read_parquet(study / "daily.parquet")
    updates = pd.read_parquet(study / "updates.parquet") if (study / "updates.parquet").exists() else pd.DataFrame()
    receipts = pd.read_parquet(study / "receipts.parquet") if (study / "receipts.parquet").exists() else pd.DataFrame()
    observations = pd.read_parquet(study / "observations.parquet") if (study / "observations.parquet").exists() else pd.DataFrame()
    protocol = _load(study / "protocol.json", {})
    contrasts = _load(study / "contrasts.json", {})
    diagnostics = _load(study / "diagnostics.json", {})
    controls = controls.resolve() if controls else study / "controls_v1"
    followup = {}
    if (controls / "metrics.csv").exists():
        cm = pd.read_csv(controls / "metrics.csv")
        cm = cm[cm.split.eq("test")].copy()
        followup = {"source": str(controls), "metrics": cm.to_dict("records"),
                    "diagnostics": _load(controls / "diagnostics.json", {}),
                    "contrasts": _load(controls / "contrasts.json", {}),
                    "protocol": _load(controls / "protocol.json", {})}
    supplemental = {}
    supplemental_path = controls.parent / "controls_v2"
    if (supplemental_path / "metrics.csv").exists():
        sm = pd.read_csv(supplemental_path / "metrics.csv")
        supplemental = {"source": str(supplemental_path), "metrics": sm[sm.split.eq("test")].to_dict("records"),
                        "diagnostics": _load(supplemental_path / "diagnostics.json", {}),
                        "contrasts": _load(supplemental_path / "contrasts.json", {}),
                        "protocol": _load(supplemental_path / "protocol.json", {})}
    metrics = metrics[metrics.horizon.eq(300)] if "horizon" in metrics else metrics
    daily = daily[daily.horizon.eq(300)] if "horizon" in daily else daily
    test = metrics[metrics.split.eq("test")].copy()
    test_daily = daily[daily.split.eq("test")].copy()
    figures = study / "figures"
    figures.mkdir(exist_ok=True)
    _style()
    _timeline(figures / "memory_timeline.png")
    _metric_figure(test, figures / "metric_changes.png")
    controls_section = ""
    if followup:
        cm = pd.DataFrame(followup["metrics"])
        cm = pd.concat([test[test.variant.isin(("frozen_path", "frozen_pool"))], cm], ignore_index=True)
        cm = cm.drop_duplicates("variant", keep="last")
        _metric_figure(cm, figures / "control_changes.png")
        cc = [c for c in ("variant", "n", "structured_loss", "conditional_transition_nll", "transition_nll", "depth_rps", "extension_rps") if c in cm]
        followup_findings = ""
        for variant, control, title in (
            ("cal_both", "cal_validation_frozen", "Двухдневная поправка против один раз обученной и замороженной"),
            ("cal_expanding", "cal_validation_frozen", "Накопление памяти против замороженной поправки"),
            ("conditional_both_preserve_event", "conditional_both", "Сохранение первого события в условной поправке")):
            matches = [r for r in followup["contrasts"] if r.get("variant") == variant and r.get("baseline") == control and r.get("metric") == "structured_loss"]
            if matches:
                r = matches[0]
                followup_findings += f"<p>{html.escape(title)}: Δ общего score по дням <b>{_fmt(r['mean_difference'])}</b>, интервал [{_fmt(r['interval_low'])}; {_fmt(r['interval_high'])}].</p>"
        controls_section = '''<section class="card"><h2>Последующая проверка: нужна ли именно свежая память</h2>
<p>Эта серия сформулирована после просмотра первых 13 вариантов и выполнена на том же архиве. Она проверяет происхождение найденного улучшения; самостоятельным подтверждением на новых датах не является.</p>
<p>Сравниваем двухдневную память с поправкой, один раз обученной на семи проверочных датах и затем замороженной, и с накопленной памятью текущего непрерывного участка того же контракта. Expanding-память сбрасывается при разрыве участка; статическая validation-поправка намеренно переносится без изменений и через последующие смены контракта. Если фиксированная поправка даёт тот же эффект, речь может идти об исправлении старого смещения модели, а не о распознавании меняющегося рынка.</p>
<p>Ещё две версии сохраняют исходные вероятности NONE/DEEP/EXTEND точно. Им разрешено адаптировать сроки и масштабы внутри каждого первого события. Таргет и оценка остаются прежними; меняется разрешённая составляющая адаптации.</p>
<img class="figure" src="figures/control_changes.png" alt="Последующие контрольные сравнения свежей памяти и ограниченной адаптации">
''' + _table(cm, cc, {**SCORES, "variant": "Последующая проверка", "n": "Прогнозы"}) + followup_findings + '''
<details><summary>Диагностика и парные сравнения последующей серии</summary><pre id="followup"></pre></details></section>'''
    supplemental_section = ""
    if supplemental:
        sm = pd.DataFrame(supplemental["metrics"])
        _metric_figure(sm, figures / "supplement_changes.png")
        sc = [c for c in ("variant", "n", "structured_loss", "conditional_transition_nll", "transition_nll", "depth_rps", "extension_rps") if c in sm]
        extra_findings = ""
        for variant, control, title in (
            ("cal_both", "cal_validation_last2_frozen", "Скользящие два дня против замороженных последних двух validation-дат"),
            ("cal_both", "cal_validation_matched_mass", "Скользящие два дня против всей validation-памяти с уменьшенным весом"),
            ("conditional_both_preserve_event", "cal_both_preserve_event", "Уточняющие признаки при одинаковом сохранении первого события"),
            ("conditional_both_preserve_event", "conditional_both_shuffled_preserve_event", "Те же признаки против их перемешивания, первое событие сохранено")):
            matches = [r for r in supplemental["contrasts"] if r.get("variant") == variant and r.get("baseline") == control and r.get("metric") == "structured_loss"]
            if matches:
                r = matches[0]
                extra_findings += f"<p>{html.escape(title)}: Δ общего score по дням <b>{_fmt(r['mean_difference'])}</b>, интервал [{_fmt(r['interval_low'])}; {_fmt(r['interval_high'])}].</p>"
        supplemental_section = '''<section class="card"><h2>Последняя проверка: объём памяти и уточняющие признаки</h2>
<p>Большая выборка одновременно меняет состав истории и ослабляет регуляризацию. Поэтому отдельно заморожена поправка на последних двух validation-датах, 20–21 июля: 881 первый вопрос эпизода. Ещё одна версия использует все 3 084 validation-вопроса с общим весом 881. У этих двух статических контролей одинаковая масса и коэффициент регуляризации, но разное разнообразие наблюдений и эффективное число. Поддержка скользящего окна меняется во времени; вклад относительной регуляризации в сравнении с ним остаётся невыделенным.</p>
<p>Для оценки уточняющих признаков сравниваются три версии, которые одинаково сохраняют исходные вероятности первого события: поправка по группам, условная поправка и перемешанный контроль. Преимущество в этой проверке может относиться только к времени и форме пути внутри события.</p>
<img class="figure" src="figures/supplement_changes.png" alt="Контроли общего веса памяти и перемешанных признаков с сохранением первого события">
''' + _table(sm, sc, {**SCORES, "variant": "Дополнительный контроль", "n": "Прогнозы"}) + extra_findings + '''
<p class="small">Три дополнительных варианта сформулированы после предыдущих результатов и используют те же последующие даты. Их интерпретация исследовательская: это кандидат для новой проверки, а не новое независимое подтверждение.</p>
<details><summary>Диагностика последней контрольной серии</summary><pre id="supplemental"></pre></details></section>'''
    variants = [v for v in test.variant.unique() if not v.startswith("frozen_")]
    plots = {}
    summaries = []
    for variant in variants:
        daily_path = figures / f"daily_{variant}.png"
        _daily_figure(test_daily, variant, daily_path)
        support_path = figures / f"support_{variant}.png"
        has_support = len(updates) > 0 and "variant" in updates and _support_figure(updates, variant, support_path)
        delta = _daily_delta(test_daily, variant, "structured_loss")
        cond = _daily_delta(test_daily, variant, "conditional_transition_nll")
        summaries.append({"variant": variant, "base": base(variant), "days": len(delta),
                          "better_days": int((delta.delta < 0).sum()), "worse_days": int((delta.delta > 0).sum()),
                          "mean_day_delta": float(delta.delta.mean()),
                          "conditional_mean_day_delta": float(cond.delta.mean())})
        plots[variant] = {"daily": f"figures/{daily_path.name}",
                          "support": f"figures/{support_path.name}" if has_support else None}
    receipt_summary = []
    guard_summary = []
    sample_scenes = []
    if len(receipts) and "variant" in receipts:
        for variant, rows in receipts.groupby("variant", sort=False):
            rec = {"variant": variant, "prediction_rows": len(rows)}
            for col in ("adapted", "n_previous", "n_current", "effective_n", "l1_change"):
                if col in rows:
                    values = pd.to_numeric(rows[col], errors="coerce")
                    rec[col + "_mean"] = float(values.mean())
                    rec[col + "_max"] = float(values.max())
            if "fallback_reason" in rows:
                rec["fallback_counts"] = rows.fallback_reason.fillna("none").astype(str).value_counts().to_dict()
            receipt_summary.append(rec)
        if len(observations):
            extra = [c for c in ("origin_id", "split", "phase", "scale", "clock_bucket") if c in observations]
            joined = receipts.merge(observations[extra], on="origin_id", validate="many_to_one")
            joined = joined[joined.split.eq("test")]
            joined["utc_part"] = np.where(pd.to_datetime(joined.t_ns, utc=True).dt.hour < 13,
                                             "07:00–13:00 UTC", "13:00–20:30 UTC")
            for grouping in ("phase", "utc_part"):
                for (variant, group), rows in joined.groupby(["variant", grouping], sort=False):
                    guard_summary.append({"variant": variant, "grouping": grouping, "group": group,
                                          "rows": len(rows), "adapted_fraction": float(rows.adapted.mean()),
                                          "fallback_counts": rows.fallback_reason.fillna("").value_counts().to_dict()})
            scene_variants = ("conditional_previous", "conditional_current", "conditional_both", "conditional_handover")
            marginals = {}
            if (study / "predictions.npz").exists():
                with np.load(study / "predictions.npz") as stored:
                    for variant in ("frozen_path", *scene_variants):
                        marginals[variant] = distribution_marginals(stored[variant])
            history_index = SessionHistory(observations)
            # Dates and hours are fixed before reading outcomes. No known/event/
            # score/benefit condition participates in this illustrative selection.
            for day in ("2026-07-22", "2026-08-03", "2026-08-12", "2026-09-01"):
                for hour in (7, 13, 19):
                    clock = int(pd.Timestamp(day, tz="UTC").value) + hour * 3600 * 1_000_000_000
                    candidates = observations[observations.date.eq(day) & observations.scale.eq("local")
                                              & observations.t_ns.ge(clock)
                                              & observations.t_ns.lt(clock + 2 * 3600 * 1_000_000_000)]
                    if candidates.empty:
                        continue
                    origin = candidates.sort_values(["t_ns", "origin_id"], kind="stable").iloc[0]
                    seen = receipts[receipts.origin_id.eq(origin.origin_id) & receipts.variant.isin(scene_variants)]
                    if seen.empty:
                        continue
                    first = seen.iloc[0]
                    oi = int(origin.name)
                    memory = history_index.history(int(first.snapshot_ns), str(origin.ordinary_session_date), "both")
                    js, ww = memory["indices"], memory["weights"]
                    stratum = observations.iloc[js].scale.eq(origin.scale).to_numpy() & observations.iloc[js].phase.eq(origin.phase).to_numpy()
                    js, ww = js[stratum], ww[stratum]
                    history_diagnostic = {"rows": len(js), "weight_sum": float(ww.sum()),
                                          "previous_day": memory["previous_day"], "measurements": []}
                    if len(js) and marginals:
                        states = [STATES[int(y)] for y in observations.state_index.iloc[js]]
                        actual_event = np.array([s[0] for s in states])
                        actual_depth = np.array([s[2] for s in states])
                        actual_extension = np.array([s[3] for s in states])
                        tests = [("none", "Ни одна граница за 5 минут", actual_event == "NONE", marginals["frozen_path"]["event"][js, 0]),
                                 ("deep", "Углубление первым", actual_event == "DEEP", marginals["frozen_path"]["event"][js, 1]),
                                 ("extend", "Продолжение первым", actual_event == "EXTEND", marginals["frozen_path"]["event"][js, 2]),
                                 ("depth_ge_075", "Дополнительная глубина ≥ 0,75 A", actual_depth >= 2, 1 - marginals["frozen_path"]["depth_cdf"][js, 1]),
                                 ("extension_ge_075", "Продвижение за край ≥ 0,75 A", actual_extension >= 2, 1 - marginals["frozen_path"]["extension_cdf"][js, 1])]
                        for key, text, observed, expected in tests:
                            history_diagnostic["measurements"].append({"key": key, "label": text,
                                "observed": float(np.average(observed, weights=ww)),
                                "frozen_expected": float(np.average(expected, weights=ww))})
                    def tails(variant):
                        if variant not in marginals:
                            return {"depth_ge_075": None, "extension_ge_075": None}
                        return {"depth_ge_075": float(1 - marginals[variant]["depth_cdf"][oi, 1]),
                                "extension_ge_075": float(1 - marginals[variant]["extension_cdf"][oi, 1])}
                    sample_scenes.append({"origin_id": str(origin.origin_id),
                        "issued": pd.to_datetime(int(origin.t_ns), utc=True).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "selection_rule": "first local-scale origin at/after fixed 07/13/19 UTC in next two hours; no outcome filter",
                        "phase": str(origin.phase), "scale": str(origin.scale),
                        "amplitude": float(origin.get("amplitude", np.nan)),
                        "known_depth": float(origin.get("x_geo_depth", np.nan)),
                        "history_diagnostic": history_diagnostic,
                        "base": {"none": float(first.base_none), "deep": float(first.base_deep), "extend": float(first.base_extend), **tails("frozen_path")},
                        "corrections": [{"variant": str(r.variant), "previous_day": r.previous_day,
                             "adapted": bool(r.adapted), "fallback_reason": str(r.fallback_reason),
                             "n_previous": int(r.n_previous), "n_current": int(r.n_current),
                             "previous_weight_mass": float(max(0., r.weight_sum - r.n_current)),
                             "effective_n": float(r.effective_n), "stratum_weight": float(getattr(r, "stratum_weight", np.nan)),
                             "stratum_effective_n": float(getattr(r, "stratum_effective_n", np.nan)),
                             "none": float(r.new_none), "deep": float(r.new_deep), "extend": float(r.new_extend), **tails(r.variant)}
                            for r in seen.itertuples()]})
    payload = _clean({"labels": LABELS, "plots": plots, "summaries": summaries,
                      "metrics": metrics.to_dict("records"), "receipt_summary": receipt_summary,
                      "guard_summary": guard_summary,
                      "sample_scenes": sample_scenes,
                      "followup": followup,
                      "supplemental": supplemental,
                      "protocol": protocol, "contrasts": contrasts, "diagnostics": diagnostics})
    (study / "report_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["variant", "n", "structured_loss", "conditional_transition_nll", "transition_nll", "depth_rps", "extension_rps"]
    cols = [c for c in cols if c in test]
    table = _table(test, cols, {**SCORES, "variant": "Вариант", "n": "Прогнозы"})
    summary_table = _table(pd.DataFrame(summaries), ["variant", "better_days", "worse_days", "mean_day_delta", "conditional_mean_day_delta"],
                           {"variant": "Вариант", "better_days": "Дней лучше", "worse_days": "Дней хуже",
                            "mean_day_delta": "Δ общего score по дням", "conditional_mean_day_delta": "Δ первого направления по дням"})
    observations_text = []
    for variant, control, metric, title in (
        ("cal_both", "frozen_path", "structured_loss", "Поправка по фазе/масштабу, оба дня"),
        ("conditional_both", "cal_both", "structured_loss", "Добавочная польза шести уточняющих признаков"),
        ("conditional_both", "cal_both", "conditional_transition_nll", "Те же признаки: ошибка первого направления"),
        ("conditional_handover", "conditional_both", "structured_loss", "Передача памяти при пороге 128 эпизодов")):
        match = [r for r in contrasts if r.get("variant") == variant and r.get("baseline") == control and r.get("metric") == metric]
        if match:
            r = match[0]
            observations_text.append(f"<p>{html.escape(title)}: среднее изменение ошибки по дням <b>{_fmt(r['mean_difference'])}</b>, описательный 95% интервал [{_fmt(r['interval_low'])}; {_fmt(r['interval_high'])}], улучшение на {r['improved_days']} из {r['days']} дат.</p>")
    findings = "".join(observations_text)
    options = "".join(f'<option value="{html.escape(v)}">{html.escape(label(v))}</option>' for v in variants)
    default = "conditional_both" if "conditional_both" in plots else variants[0]
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    test_n = int(test.n.iloc[0]) if len(test) and "n" in test else 0
    days = int(test.days.iloc[0]) if len(test) and "days" in test else test_daily[_day_key(test_daily)].nunique()
    html_doc = '''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Предыдущий и текущий день · адаптивное обучение</title>
<style>:root{color-scheme:light;--ink:#243c48;--muted:#596e79;--line:#d8e1e5;--blue:#214f66}*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:var(--ink);font:16px/1.58 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:28px 24px 70px}h1{font-size:clamp(28px,4vw,43px);line-height:1.15;margin:10px 0 18px;max-width:960px}h2{font-size:25px;margin:0 0 16px}h3{font-size:19px}p{max-width:1000px}.eyebrow{font-size:13px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}.lead{font-size:20px;max-width:1000px}.card{background:white;border:1px solid var(--line);border-radius:14px;padding:25px;margin:22px 0}.note{border-left:4px solid #b98a48;padding:12px 18px;background:#faf7f0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}.grid>div{border-top:3px solid #78949e;padding:5px 12px}.grid p{font-size:15px}.small{font-size:14px;color:var(--muted)}.figure{width:100%;height:auto;display:block}.figure-wrap{overflow:auto}.table-scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}th:first-child,td:first-child{text-align:left;min-width:230px}th{background:#edf2f4;color:#365565}select{width:min(100%,620px);padding:11px;font:inherit;background:#fff;border:1px solid #95a9b3;border-radius:7px}a{color:var(--blue)}pre{overflow:auto;padding:16px;background:#eef3f5;font-size:12px;max-height:380px}details{margin:18px 0}summary{cursor:pointer;color:var(--blue)}.status{padding:12px 16px;background:#eef4f2;border-radius:8px}code{font-size:.9em}label{display:block;margin-bottom:10px}#support[hidden]{display:none}@media(max-width:760px){main{padding:18px 12px 45px}.card{padding:18px 13px}.grid{grid-template-columns:1fr;gap:8px}.lead{font-size:18px}th,td{padding:8px}h2{font-size:22px}}
</style></head><body><main>
<div class="eyebrow">adaptive_learning_v1 · пятиминутное будущее · воспроизводимый опыт</div>
<h1>Что именно должно меняться после вчерашнего и сегодняшнего рынка</h1>
<p class="lead">Проверяем три определения адаптивности: поправить вероятности по фазе и масштабу, изменить связь между наблюдаемой картиной и будущим, перераспределить доверие между уже обученными моделями.</p>
<p class="small">14 дат исходного обучения · 7 дат проверки · {{DAYS}} последующих дат · {{N}} известных пятиминутных ответов в основной оценке. Все даты уже исследовались ранее; нового слепого архива здесь нет.</p>
<section class="card"><h2>Чему разрешено учиться</h2><div class="grid">
<div><h3>Поправки по фазе и масштабу</h3><p>Изменить частоту событий, сроки и масштабы в четырёх группах: локальное/крупное движение × DRIVE/COUNTER. Вопрос: «базовая модель сейчас систематически ошибается в этой группе?»</p></div>
<div><h3>Условные поправки</h3><p>К тем же четырём группам добавить шесть измерений: глубину отхода, амплитуду, давность края, эффективность ноги, согласованность крупного масштаба и дисбаланс сделок MBO. Вопрос: «форма ошибки зависит от текущего состояния?»</p></div>
<div><h3>Смесь экспертов</h3><p>Перераспределить вес между геометрией, формой движения и полным набором признаков. Вопрос: «какое уже обученное описание лучше переносится на текущие вопросы?»</p></div>
</div><p>Во всех вариантах сначала выпускается прогноз, затем наблюдается полный горизонт, и только после этого ответ может попасть в следующее обновление. Торговые входы, equity и размер позиции не участвуют.</p>
<div class="figure-wrap"><img class="figure" src="figures/memory_timeline.png" alt="Причинная последовательность: прогноз, полное созревание ответа, следующее обновление, новые прогнозы"></div>
<p class="note">День задаётся полем ordinary_session_date — датой закрытия обычной биржевой сессии. В нашем окне 07:00–20:30 UTC она совпадает с календарными датами UTC и Нью-Йорка; полную сессию окно не покрывает. Предыдущий день — предыдущая обычная будняя дата того же контракта; переход через выходные допустим. Пропущенная будняя дата, исключённый день или смена контракта обрывают перенос. Это правило непрерывности наблюдений, а не полный календарь биржевых праздников.</p></section>
<section class="card"><h2>Как разделена память</h2><div class="grid">
<div><h3>Предыдущая дата</h3><p>Опыт завершённой наблюдаемой даты даёт начальную поправку. Внутри текущей даты эта версия не учится на сегодняшних ответах.</p></div>
<div><h3>Текущая дата</h3><p>Начало дня опирается на замороженную модель. Поправка появляется по мере созревания сегодняшних ответов и накопления достаточного материала.</p></div>
<div><h3>Обе даты</h3><p>Предыдущий опыт и сегодняшние разрешившиеся вопросы совместно задают поправку. В отдельной версии вес каждого вчерашнего эпизода равен max(0, 1 − Nсегодня / 128); при 128 сегодняшних эпизодах вчерашний вклад исчезает.</p></div>
</div><p>Обновления назначены заранее: 07:00, 09:00, 11:00, 13:00, 15:00, 17:00 и 19:00 UTC. После созревания ответа он может ждать ближайшего обновления до двух часов; после последнего обновления переносится на следующий наблюдаемый день. Требуются минимум 40 единиц веса и эффективных наблюдений. Для конкретной фазы и масштаба отдельно проверяются и масса весов ≥ 20, и эффективное число ≥ 20.</p><p>Память берёт первый выпущенный вопрос каждого эпизода. Если текущий эпизод уже участвовал в подгонке, используется замороженный прогноз. Оцениваются все выпущенные вопросы, включая такие возвраты к базе и недостаток материала. Условная модель складывает вклады признаков; взаимодействия между ними в этом опыте не обучаются.</p></section>
<section class="card"><h2>Изменилось ли качество последующих прогнозов</h2>
<p>Каждый вариант отвечает на тот же набор вопросов. Общие и условные поправки сравниваются с замороженной моделью формы движения. Смеси экспертов — с замороженной равной смесью. Нельзя приписывать смену исходной модели адаптации.</p>
<img class="figure" src="figures/metric_changes.png" alt="Изменение ошибок относительно соответствующей замороженной модели">
<p class="small">Зелёный столбец: ошибка меньше. Красный: больше. Первый переход DEEP/EXTEND, срок события и полный будущий размах оцениваются отдельно. Доля правильного DEEP сама по себе не является доказательством направления: эта граница обычно ближе.</p>
{{METRICS_TABLE}}
{{FINDINGS}}
<details><summary>Устойчивость по датам и отдельная оценка первого направления</summary>{{SUMMARY_TABLE}}<p class="small">Таблица использует равный вес каждой даты; основная таблица выше — равный вес каждого выпущенного известного ответа. Интервалы парных сравнений сохранены в contrasts.json и приведены ниже.</p></details>
</section>
{{CONTROLS_SECTION}}
{{SUPPLEMENTAL_SECTION}}
<section class="card"><h2>Когда поправка помогает и откуда берёт данные</h2>
<label for="variant">Выберите заранее заданный вариант</label><select id="variant">{{OPTIONS}}</select>
<p id="daily-summary" class="status"></p>
<img id="daily" class="figure" alt="Дневные изменения общей ошибки и ошибки первого направления">
<img id="support" class="figure" alt="Число прошлых и текущих эпизодов и изменение параметров во времени">
<p class="small">Верхняя диаграмма оценивает прогнозы на последующих 25 датах. Диаграмма памяти, когда доступна, показывает сохранённые обновления всей проверочной последовательности. Норма поправки и большой объём памяти сами по себе не означают полезность обучения.</p>
</section>
<section class="card" id="samples-section"><h2>Один вопрос, четыре определения памяти</h2>
<p>Иллюстрации выбраны по заранее фиксированным датам 22 июля, 3 и 12 августа, 1 сентября и часам 07:00, 13:00, 19:00 UTC. Для каждого момента берётся первый следующий локальный вопрос в ближайшие два часа. Будущий исход и качество поправки в выборе не участвуют.</p>
<label for="sample">Состояние в момент выпуска</label><select id="sample"></select><p id="sample-context"></p>
<h3>Что уже выяснилось в памяти этой фазы и масштаба</h3><p id="sample-history-context"></p>
<div class="table-scroll"><table><thead><tr><th>Свойство разрешившегося пути</th><th>Наблюдалось</th><th>Ожидала замороженная модель</th><th>Разность, п.п.</th></tr></thead><tbody id="sample-history"></tbody></table></div>
<p class="small">Это диагностика только созревших первых вопросов эпизодов из обеих дат в данной фазе/масштабе. Сравниваются фактические частоты и средние вероятности, выпущенные старой моделью для тех же прошлых вопросов. «Больше глубины, чем ожидалось» — наблюдаемая ошибка описания, без вывода о намерениях участников.</p>
<h3>Как изменился новый прогноз</h3><div class="table-scroll"><table><thead><tr><th>Прогноз</th><th>NONE</th><th>DEEP первым</th><th>EXTEND первым</th><th>Глубина ≥ 0,75 A</th><th>Продвижение ≥ 0,75 A</th><th>Память и применение</th></tr></thead><tbody id="sample-values"></tbody></table></div>
<p class="small">Новый прогноз не раскрывает свой будущий ответ. Масштаб относится к полному пятиминутному пути, поэтому крупные углубление и продвижение могут оба произойти. Повторение базового прогноза при нехватке материала — предусмотренный результат.</p>
</section>
<section class="card"><h2>Что выбор модели говорит о рынке</h2>
<p>Рост веса эксперта означает, что его вероятности лучше соответствовали уже созревшим вопросам в выбранной памяти и при выбранной функции ошибки. Это наблюдение о переносимости описания. Из него ещё не следует, что рынок «стал трендовым», что участники изменили намерения или что найден торговый режим.</p>
<p>Для содержательного вывода нужны три согласующихся наблюдения: какие именно ошибки менялись; при какой геометрии и активности это происходило; сохранилось ли улучшение на следующих, ещё не использованных в обновлении вопросах. Снижение ошибки масштаба при ухудшении первого направления имеет другой смысл, чем улучшение обоих.</p>
<p>Перемешанный контроль переставляет шесть уточняющих признаков вместе с их масками внутри созревшей памяти каждой даты, фазы и масштаба. Ответы остаются спарены с исходными замороженными прогнозами. Так проверяется добавочная связь уточняющих признаков с остаточной ошибкой. Выбор лучшего варианта по этим 25 датам не считается подтверждением: показаны все предусмотренные варианты, включая ухудшения.</p>
</section>
<section class="card"><h2>Протокол и проверяемые следы</h2>
<p><a href="metrics.csv">Метрики</a> · <a href="contrasts.json">Парные сравнения по дням</a> · <a href="diagnostics.json">Диагностика</a> · <a href="protocol.json">Точный протокол</a> · <a href="report_data.json">Данные отчёта</a></p>
<details><summary>Сводка обновлений и возвратов к базовой модели</summary><pre id="receipts"></pre></details>
<details><summary>Включение адаптации по фазам и времени дня</summary><pre id="guards"></pre></details>
<details><summary>Парные сравнения с учётом дней</summary><pre id="contrasts"></pre></details>
<details><summary>Диагностика и причинные ограничения</summary><pre id="diagnostics"></pre></details>
<p class="small">Таргет и организатор взяты из relative_episode_v1 без подбора новых ценовых границ. Пятиминутный путь может содержать и углубление, и продолжение. Прогноз удержания продвижения, исполнение и экономика остаются отдельными задачами. Межгоризонтная согласованность здесь не проверяется: обучение использует только H=300.</p>
</section></main><script>
const D={{DATA}};
const select=document.getElementById('variant');
function show(){const v=select.value,p=D.plots[v],s=D.summaries.find(x=>x.variant===v);document.getElementById('daily').src=p.daily;const support=document.getElementById('support');support.hidden=!p.support;if(p.support)support.src=p.support;document.getElementById('daily-summary').textContent=`База: ${D.labels[s.base]||s.base}. По общему score: ${s.better_days} дат лучше, ${s.worse_days} хуже. Среднее изменение по датам ${s.mean_day_delta.toFixed(5)}; по первому направлению ${s.conditional_mean_day_delta.toFixed(5)}. Меньше нуля означает улучшение.`;}
select.value={{DEFAULT}};select.addEventListener('change',show);show();
for(const key of ['contrasts','diagnostics'])document.getElementById(key).textContent=JSON.stringify(D[key],null,2);
document.getElementById('receipts').textContent=JSON.stringify(D.receipt_summary,null,2);
document.getElementById('guards').textContent=JSON.stringify(D.guard_summary,null,2);
if(document.getElementById('followup'))document.getElementById('followup').textContent=JSON.stringify({contrasts:D.followup.contrasts,diagnostics:D.followup.diagnostics},null,2);
if(document.getElementById('supplemental'))document.getElementById('supplemental').textContent=JSON.stringify({contrasts:D.supplemental.contrasts,diagnostics:D.supplemental.diagnostics},null,2);
const sampleSelect=document.getElementById('sample');
function cell(row,text){const td=document.createElement('td');td.textContent=text;row.appendChild(td);}
function scene(){const s=D.sample_scenes[Number(sampleSelect.value)];document.getElementById('sample-context').textContent=`${s.issued} · ${s.scale}/${s.phase} · известная амплитуда ${Number(s.amplitude).toFixed(3)} $/oz, известный отход ${Number(s.known_depth).toFixed(3)} A.`;const body=document.getElementById('sample-values');body.replaceChildren();const all=[{variant:'frozen_path',...s.base},...s.corrections];for(const r of all){const tr=document.createElement('tr');cell(tr,D.labels[r.variant]||r.variant);for(const k of ['none','deep','extend','depth_ge_075','extension_ge_075'])cell(tr,r[k]===null?'нет данных':(100*r[k]).toFixed(2)+'%');cell(tr,r.variant==='frozen_path'?'Исходная модель':`Вчера ${r.previous_day||'нет'}: ${r.n_previous} (вес ${r.previous_weight_mass.toFixed(1)}); сегодня: ${r.n_current}; ESS ${r.effective_n.toFixed(1)}. ${r.adapted?'Применена':('База: '+r.fallback_reason)}`);body.appendChild(tr);}const h=s.history_diagnostic;document.getElementById('sample-history-context').textContent=`В памяти данной фазы/масштаба ${h.rows} разрешившихся первых вопросов; масса весов ${h.weight_sum.toFixed(1)}. Предыдущая допустимая дата: ${h.previous_day||'нет'}.`;const hb=document.getElementById('sample-history');hb.replaceChildren();for(const r of h.measurements){const tr=document.createElement('tr');cell(tr,r.label);cell(tr,(100*r.observed).toFixed(2)+'%');cell(tr,(100*r.frozen_expected).toFixed(2)+'%');cell(tr,(100*(r.observed-r.frozen_expected)).toFixed(2));hb.appendChild(tr);}}
if(D.sample_scenes.length){D.sample_scenes.forEach((s,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=s.issued+' · '+s.phase;sampleSelect.appendChild(o);});sampleSelect.addEventListener('change',scene);scene();}else document.getElementById('samples-section').hidden=true;
</script></body></html>'''
    for token, value in {"{{DAYS}}": str(days), "{{N}}": f"{test_n:,}".replace(",", " "),
                         "{{METRICS_TABLE}}": table, "{{SUMMARY_TABLE}}": summary_table,
                         "{{CONTROLS_SECTION}}": controls_section, "{{FINDINGS}}": findings,
                         "{{SUPPLEMENTAL_SECTION}}": supplemental_section,
                         "{{OPTIONS}}": options, "{{DATA}}": data_json,
                         "{{DEFAULT}}": json.dumps(default)}.items():
        html_doc = html_doc.replace(token, value)
    (study / "report.html").write_text(html_doc, encoding="utf-8")
    audit = {"status": "RENDERED_NOT_BROWSER_VERIFIED", "report": "report.html",
             "metric_variants": len(test), "test_days": days, "known_test_answers": test_n,
             "plots": sorted(p.name for p in figures.glob("*.png")),
             "same_row_comparison": True, "selected_winner": False,
             "browser_interactions_verified": False}
    (study / "report_render_receipt.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.study, args.controls), ensure_ascii=False))


if __name__ == "__main__":
    main()
