"""Plot the realized cost of allowing a trailing-stop controller to clip more prior winners."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build import sha256, write_json


def render(folder):
    source = folder / "risk_cash_frontier.csv"
    summary = pd.read_csv(source)
    roles = ["hard", *[f"state_0.02_{budget:.2f}" for budget in (.02, .05, .10, .25)], "tight"]
    rows = summary[summary["mode"].eq("expected")].set_index("role").loc[roles]
    if not rows.complete.eq(3132).all():
        raise ValueError("The recorded common cohort changed")
    y = np.arange(len(rows))
    labels = ["Исходный стоп", "Бюджет 2%", "Бюджет 5%", "Бюджет 10%", "Бюджет 25%", "Всегда тесный стоп"]
    colors = ["#858585", "#307578", "#307578", "#307578", "#307578", "#a35535"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.5), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.5]})
    fig.subplots_adjust(left=.18, bottom=.26, top=.73, right=.98, wspace=.18)
    kinds = [
        (100 * rows.winner_dollars_clipped_fraction, "Доля потерянных денег\nисходных выигрышей, %", 81, 1),
        (rows.saved_giveback_per_gate, "Сэкономленная отдача\nот пика, USD/oz на решение", 2.2, 2),
    ]
    for ax, (values, title, upper, precision) in zip(axes, kinds):
        ax.barh(y, values, color=colors, height=.38)
        ax.set_title(title, fontsize=10, loc="left", pad=10)
        ax.set_xlim(0, upper)
        for pos, value in enumerate(values):
            label = f"{value:.{precision}f}".replace(".", ",")
            ax.text(value + .018 * upper, pos, label, va="center", fontsize=9)
    ax = axes[2]
    ax.axvline(0, color="#888888", linewidth=.8)
    for pos, (_, row) in enumerate(rows.iterrows()):
        ax.plot([row.low, row.high], [pos, pos], color=colors[pos], linewidth=2)
        ax.scatter(row.account_delta, pos, color=colors[pos], s=32, zorder=3)
    ax.set_title("Изменение чистой суммы, USD/oz\nна средний счёт и 95% интервал", fontsize=10, loc="left", pad=10)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    for axis in axes:
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=10)
        axis.tick_params(axis="x", labelsize=9)
        axis.grid(axis="x", alpha=.17)
        axis.set_axisbelow(True)
    fig.suptitle("Чем оплачивается защита уже прибыльной позиции", x=.05, y=.97, ha="left", fontsize=17, weight="bold")
    fig.text(.05, .862, "GC  ·  41 сессия  ·  3 132 общих известных решения при первом чистом плюсе 0,25R", fontsize=11)
    fig.text(.05, .095, "В обучении разрешено до 0,02 USD/oz ухудшения среднего результата на решение и указанная доля потери выигрышей.", fontsize=9)
    fig.text(.05, .043, "Показано среднее по заранее заданным вероятностям назначения. Интервалы получены повторной выборкой целых дат с возвращением.", fontsize=9)
    dest = folder / "winner_budget.png"
    fig.savefig(dest, dpi=150, facecolor="white")
    plt.close(fig)
    write_json(folder / "figure_receipt.json", dict(source=sha256(source), figure=sha256(dest), roles=roles,
               semantics="Frozen mixtures, expected monetary and risk effects against HARD. Day bootstrap for the six-account mean."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
