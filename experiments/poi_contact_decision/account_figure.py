"""Matched account outcomes only on dates fully observed for all displayed policies."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from account import DEST


def main(dest=DEST):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
    for part, title, ax in zip(["history", "forward"], ["44 проверочные недели", "7 сентябрьских сессий"], axes):
        folder = dest / part
        daily = pd.read_csv(folder / "daily.csv")
        random = np.load(folder / "random_daily.npz")
        policies = ["hold", "close_all", "full"]
        money = daily.pivot(index="date", columns="policy", values="observed_cash")
        missing = daily.pivot(index="date", columns="policy", values="unknown")
        dates = money.index.to_numpy(dtype=str)
        np.testing.assert_array_equal(dates, random["dates"])
        mask = missing[policies].eq(0).all(axis=1).to_numpy() & (random["unknown"].sum(axis=0) == 0)
        if not mask.any():
            ax.text(.5, .5, "Общих полностью наблюдаемых дат нет", ha="center", transform=ax.transAxes)
            ax.set_title(title)
            continue
        selected = money.loc[mask, policies]
        selected.to_csv(folder / "figure_common_dates.csv")
        random_paths = np.cumsum(random["cash"][:, mask], axis=1)
        x = np.arange(1, len(selected) + 1)
        low, high = np.percentile(random_paths, [2.5, 97.5], axis=0)
        ax.fill_between(x, low, high, color="#B8BCC4", alpha=.6, label="95% перестановок")
        ax.plot(x, random_paths.mean(axis=0), color="#666874", ls=":", label="Случайное закрытие")
        for name, label, color in zip(policies, ["Удерживать", "Закрывать при каждом контакте", "Модель"],
                                      ["#355C80", "#C17A32", "#086B58"]):
            ax.plot(x, selected[name].cumsum().to_numpy(), marker="." if len(x)<10 else None,
                    lw=2, color=color, label=label)
        ax.axhline(0, color="#484848", lw=.7)
        ax.set_title(f"{title} · общих дат {len(selected)} из {len(dates)}", loc="left")
        ax.set_xlabel("Последовательность выбранных дат")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Сумма, USD/oz")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.text(.05, .018, "Суммируются только общие полные дни трёх политик и всех 400 перестановок. Между ними могут быть пропуски.", fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .91])
    fig.savefig(dest / "observed_dates.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DEST)
    main(parser.parse_args().destination)
