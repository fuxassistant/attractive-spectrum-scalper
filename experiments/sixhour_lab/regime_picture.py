"""Show which characteristics of a trading week were observable before it opened."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .legacy_era_predictability import SAVE


def draw():
    states = pd.read_parquet(SAVE / "weekly_states.parquet")
    states = states.loc[states.rule == "gate"].sort_values("week")
    scores = pd.read_csv(SAVE / "scores.csv")
    scores = scores[(scores.rule == "gate") & (scores.method == "both")].copy()
    probs = pd.read_parquet(SAVE / "predictions.parquet")
    probs = probs[(probs.rule == "gate") & (probs.method == "both") & (probs.target == "active_green")].copy()
    probs["selection"] = np.where(probs.prob >= .55, "above_055", "below_055")
    calibration = probs.groupby(["origin", "selection"]).agg(
        weeks=("week", "size"), predictions=("prob", "mean"), outcomes=("actual", "mean"),
        median_cash=("net", "median"), median_entries=("entries", "median")).reset_index()
    calibration.to_csv(SAVE / "active_green_calibration.csv", index=False)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10.2, 7.1), gridspec_kw={"height_ratios":[1, 1.1]})
    figure.subplots_adjust(left=.085, right=.97, top=.865, bottom=.12, hspace=.64)
    for _, sample in states.groupby("origin"):
        top.plot(sample.week, sample.m3_abs, color="#144d5d", linewidth=1.5)
    top.axhline(.45, color="#9c6245", ls="--", lw=1.1, label="Расход за круг 0,45")
    top.set_title("Что стоил ход за три минуты до начала недели", loc="left", fontsize=12)
    top.set_ylabel("USD/oz")
    top.xaxis.set_major_locator(mdates.YearLocator())
    top.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    top.legend(frameon=False, loc="upper left", fontsize=9)
    labels = {"activity":"Активность", "positive":"Прибыль", "active_green":"Прибыль и активность"}
    colors = ["#1c6778", "#7e4470", "#ae6729"]
    for offset, (target, title), col in zip([-.2, 0, .2], labels.items(), colors):
        block = scores[scores.target == target].sort_values("origin")
        y = block.increment.to_numpy()
        errors = [y - block.lo.to_numpy(), block.hi.to_numpy() - y]
        bottom.errorbar(np.arange(len(block)) + offset, y, yerr=errors, fmt="o",
                        color=col, label=title, capsize=3, ms=5, lw=1.5)
    bottom.axhline(0, color="#555555", lw=.9)
    bottom.set_xticks(range(3), ["2019–2021", "2022–2024", "2025–2026"])
    bottom.set_ylabel("Выигрыш по Brier")
    bottom.set_title("Можно ли заранее распознать следующую неделю", loc="left", fontsize=12)
    bottom.legend(ncol=3, frameon=False, loc="upper right", fontsize=9)
    for ax in (top, bottom):
        ax.grid(axis="y", color="#dce1e3", lw=.65)
        ax.spines[["right", "top"]].set_visible(False)
    figure.suptitle("Участие GRU в рынке и прибыль недели", x=.085, y=.97, ha="left",
                    fontsize=17, fontweight="bold")
    figure.text(.085, .912, "Одна унция, предыдущая внешняя свеча, 0,45 USD за круг и порог смены позиции.",
                fontsize=10)
    figure.text(.085, .038, "Выше нуля — точнее частоты прошлых недель. Интервалы 95% по блокам из четырёх недель.\n"
                "Активность — от двух входов как минимум в половине наблюдаемых дней недели.", fontsize=9)
    figure.savefig(SAVE / "forecast_weeks.png", dpi=145)
    plt.close(figure)


if __name__ == "__main__":
    draw()
