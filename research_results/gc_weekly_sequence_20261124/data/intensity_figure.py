"""Descriptive out-of-sample calibration and economic interpretation of the tempo score."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def main():
    meta = pd.read_parquet(HERE / "meta.parquet", columns=["origin_id", "fold_id"])
    arrays = np.load(HERE / "arrays.npz")
    meta["reverse"] = arrays["y_break"]
    meta["direction"] = arrays["y_dir"][:, 1]
    meta["follow"] = arrays["cash_follow"]
    meta["invert"] = arrays["cash_invert"]
    scores = pd.read_parquet(HERE / "intensity_oof.parquet", columns=["origin_id", "y_intensity_run_p"])
    g = scores.merge(meta, on="origin_id", validate="one_to_one").rename(columns={"y_intensity_run_p": "p"})
    # These bins describe already-made predictions. They are never passed to a trading policy.
    g["decile"] = pd.qcut(g.p, 10, labels=False, duplicates="raise") + 1
    rng = np.random.default_rng(423)
    starts = rng.integers(44, size=(3000, 11))
    indices = ((starts[:, :, None] + np.arange(4)) % 44).reshape(len(starts), 44)
    rows = []
    for decile, d in g.groupby("decile"):
        row = dict(decile=decile, n=len(d), p=d.p.mean())
        for field in ["reverse", "direction", "follow", "invert"]:
            weekly = d.groupby("fold_id")[field].agg(["sum", "count"]).reindex(range(44), fill_value=0)
            numerator = weekly["sum"].to_numpy()[indices].sum(axis=1)
            denominator = weekly["count"].to_numpy()[indices].sum(axis=1)
            supported = denominator > 0
            means = numerator[supported] / denominator[supported]
            row[field] = d[field].mean()
            row[field+"_lo"], row[field+"_hi"] = np.quantile(means, [.025, .975])
            row[field+"_known"] = d[field].count()
            row[field+"_weeks"] = int((weekly["count"] > 0).sum())
            row[field+"_supported_draws"] = int(supported.sum())
        rows.append(row)
    b = pd.DataFrame(rows)
    b.to_csv(HERE / "intensity_deciles.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, gridspec_kw={"height_ratios":[1.25,1]})
    x = b.decile.to_numpy()
    def band(ax, field, text, color):
        ax.fill_between(x, b[field+"_lo"].to_numpy(), b[field+"_hi"].to_numpy(), color=color, alpha=.11, linewidth=0)
        ax.plot(x, b[field].to_numpy(), "o-", lw=2.2, ms=4.5, label=text, color=color)
    a, c = axes
    band(a, "reverse", "Пришёл встречный кирпич", "#086b88")
    a.plot(x, b.p, "--", linewidth=1.6, color="#16384f", label="Средний прогноз слома")
    band(a, "direction", "Первый ход в $4 совпал со стороной механики", "#a65d17")
    a.axhline(.5, color="#a65d17", alpha=.4, lw=.9)
    a.set_ylim(0, 1.05)
    a.set_ylabel("Доля наблюдений")
    a.legend(frameon=False, loc="lower right")
    band(c, "follow", "Вход по механике", "#086b88")
    band(c, "invert", "Вход против механики", "#a65d17")
    c.axhline(0, lw=1.2, color="#263c43")
    c.set_ylabel("Средний итог, USD/oz")
    c.set_xlabel("Десятая часть проверочных сигналов по возрастанию опубликованной вероятности слома")
    c.set_xticks(range(1, 11))
    c.legend(frameon=False, loc="lower left")
    for ax in axes:
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    fig.suptitle("Темп Renko и встречный кирпич за 15 минут", x=.09, ha="left", fontsize=17, fontweight="bold")
    fig.text(.09, .92, "44 будущие недели GC  •  44 200 механических возможностей  •  Re200 и Re500", color="#40535b")
    fig.text(.09, .015, "Полоса показывает 95%-й интервал по четырёхнедельным блокам. Входы разных механик могут перекрываться.\n"
             "Направление оценено среди достигнутых барьеров. Деньги учитывают фактические bid/ask на обеих сторонах.", fontsize=9, color="#40535b")
    fig.subplots_adjust(top=.86, bottom=.17, left=.09, right=.985, hspace=.15)
    fig.savefig(HERE / "tempo_vs_direction.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
