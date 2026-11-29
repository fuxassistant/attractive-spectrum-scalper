"""Plot the fraction of archived actions changed by each historical substitution."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    folder = Path(__file__).resolve().parents[2] / "research_results/trader_learning_study/controller"
    rows = pd.read_csv(folder / "summary.csv").set_index(["group", "variant"])
    labels = {"landmarks": "Ценовые ориентиры и VWAP", "local_state": "Текущее состояние рынка",
              "clock": "Часы и сессии", "brick_history": "История 24 кирпичей",
              "mechanic": "Поля механики", "break_forecast": "Прогноз слома"}
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, field, title in zip(axes, ["take_flip_pct", "side_flip_pct"],
                                ["Открыть или пропустить", "В какую сторону открыть"]):
        for variant, shift, color, name in [("direct50", -.14, "#146F75", "Первое обучение"),
                                            ("direct50_seed2", .14, "#D78240", "Второе обучение")]:
            values = [rows.loc[(group, variant), field] for group in labels]
            ax.barh(y + shift, values, height=.26, color=color, label=name)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Изменившиеся решения, %")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(y, labels.values())
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .91])
    fig.savefig(folder / "decision_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
