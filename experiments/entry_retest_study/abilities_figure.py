"""Compare simple and nonlinear forecasts over the same four calendar blocks."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    folder = Path(__file__).resolve().parents[2] / "research_results/entry_retest_study"
    reach = pd.read_csv(folder / "reach/metrics.csv")
    reach = reach[reach.block.ne("all")].copy()
    reach["period"] = reach.block.astype(int) + 1
    cash = pd.read_csv(folder / "chronological_blocks.csv")
    dates = reach[reach.model == "prior"].sort_values("period").start_date
    ticks = pd.to_datetime(dates).dt.strftime("%d.%m.%y").tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    for ax, table, key, models, header in [
        (axes[0], reach, "model", ["logistic", "hgb"], "Вернётся ли цена к входу?"),
        (axes[1], cash, "policy", ["linear_retest", "tree_retest"], "Выгоднее ли закрыть на ретесте?"),
    ]:
        for model, color, symbol, label in zip(models, ["#126e76", "#b75842"], ["o", "s"],
                                              ["Линейная", "Бустинг"]):
            part = table[table[key] == model].sort_values("period")
            ax.plot(part.period, part.auc, marker=symbol, ms=5, linewidth=2, color=color, label=label)
        ax.set_title(header, loc="left", fontsize=13)
        ax.axhline(.5, color="#444", ls="--", lw=1)
        ax.set_ylim(.43, .67)
        ax.set_yticks([.45, .50, .55, .60, .65])
        ax.grid(axis="y", alpha=.18)
        ax.set_xticks([1, 2, 3, 4], ticks)
        ax.set_xlabel("Начало 11-недельного блока")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("AUC на последующих неделях")
    axes[0].legend(loc="best", frameon=False)
    fig.tight_layout(pad=1.25)
    fig.savefig(folder / "abilities.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
