"""Paired chronological diagnostics and figures for the first-return study."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research_results/entry_retest_study"
POLICY = DATA / "policy"
EVOLUTION = DATA / "evolution"


def bootstrap_weeks(n):
    starts = np.random.default_rng(2703).integers(0, n, size=(1500, (n+3)//4))
    return ((starts[:, :, None] + np.arange(4)) % n).reshape(len(starts), -1)[:, :n]


def effect_table(predictions, weekly):
    """Compare forecasts only on the identical origins of all four fitted models."""
    names = ["linear_early", "linear_retest", "tree_early", "tree_retest"]
    table = predictions[predictions.policy.isin(names)].dropna(subset=["score", "delta"]).copy()
    table["conditional"] = table.p_gain / (table.p_gain + table.p_loss)
    table = table[table.delta.ne(0)]
    scores = table.pivot(index="origin_id", columns="policy", values="conditional")
    assert scores.notna().all().all()
    cases = table.drop_duplicates("origin_id").set_index("origin_id").loc[scores.index]
    labels = cases.delta.to_numpy() > 0
    folds = cases.fold_id.to_numpy()
    sections = []
    for phase in range(4):
        selection = folds // 11 == phase
        for name in names:
            y = labels[selection]
            weeks = weekly.loc[weekly.fold_id // 11 == phase]
            sections.append(dict(period=phase+1, policy=name, forecasts=int(selection.sum()),
                                 positive=int(y.sum()), auc=roc_auc_score(y, scores[name][selection]),
                                 cash_delta=float((weeks[name] - weeks.hold).sum())))
    pd.DataFrame(sections).to_csv(DATA / "chronological_blocks.csv", index=False)
    # Reuse week multiplicities across tasks and models, preserving paired forecasts.
    resamples = bootstrap_weeks(44)
    auc_draws = {name: [] for name in names}
    for draw in resamples:
        weights = np.bincount(draw, minlength=44)[folds]
        for name in names:
            auc_draws[name].append(roc_auc_score(labels, scores[name], sample_weight=weights))
    rows = []
    for name, control in [("linear_retest", "linear_early"), ("tree_retest", "tree_early"),
                          ("tree_retest", "linear_retest")]:
        mean = roc_auc_score(labels, scores[name]) - roc_auc_score(labels, scores[control])
        delta = np.subtract(auc_draws[name], auc_draws[control])
        low, high = np.quantile(delta, [.025, .975])
        rows.append(dict(policy=name, control=control, n=len(labels), delta_auc=mean, lo=low, hi=high))
    pd.DataFrame(rows).to_csv(DATA / "paired_auc.csv", index=False)


def draw(weekly):
    curves = pd.read_csv(EVOLUTION / "subsample_sensitivity.csv")
    fig, (ax, by_size) = plt.subplots(1, 2, figsize=(11.5, 4.6),
                                     gridspec_kw={"width_ratios": [1.6, 1]})
    for name, label, color in [("fast_rule", "Возврат за 10 с", "#9a6715"),
                               ("linear_retest", "Линейная, на ретесте", "#367c88"),
                               ("tree_early", "Бустинг, на откате", "#748196"),
                               ("tree_retest", "Бустинг, на ретесте", "#a94750")]:
        ax.plot(weekly.fold_id + 1, (weekly[name]-weekly.hold).cumsum(),
                color=color, label=label, lw=1.9)
    ax.set_title("Изменение счёта к удержанию", loc="left")
    ax.set_xlabel("Неделя последовательной проверки")
    ax.set_ylabel("Накопленная разность, USD/oz")
    ax.axhline(0, color="#262d30", lw=.9)
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    shares = [25, 50, 100]
    for algo, label, color in [("linear", "Линейная", "#367c88"), ("tree", "Бустинг", "#a94750")]:
        samples = [curves.loc[(curves.algo == algo) & (curves.history == f"days{v}"), "auc_sign"]
                   for v in shares]
        values = np.array([s.median() for s in samples])
        low = values - np.array([s.min() for s in samples])
        high = np.array([s.max() for s in samples]) - values
        offset = -1.0 if algo == "linear" else 1.0
        by_size.errorbar(np.array(shares) + offset, values, yerr=[low, high], marker="o",
                         color=color, capsize=3, label=label)
    by_size.axhline(.5, color="#262d30", ls="--", lw=1)
    by_size.set_title("Те же последние 16 недель", loc="left")
    by_size.set_xlabel("Доля доступных дней обучения, %")
    by_size.set_ylabel("AUC выбора лучшего действия")
    by_size.set_xticks(shares)
    by_size.legend(frameon=False, fontsize=8.5)
    for axis in (ax, by_size):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    fig.tight_layout(pad=1.5)
    fig.savefig(DATA / "evolution.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def history_intervals():
    w = pd.read_csv(EVOLUTION / "weeks.csv")
    samples = bootstrap_weeks(16)
    rows = []
    for algo, group in w.groupby("algo"):
        cash = group.pivot(index="fold_id", columns="history", values="full")
        baseline = group.groupby("fold_id").hold_full.first()
        assert len(baseline) == 16
        for other in ["hold", "frozen28", "days25", "days50"]:
            diff = (cash.days100 - (baseline if other == "hold" else cash[other])).to_numpy()
            low, high = np.quantile(diff[samples].sum(axis=1), [.025, .975])
            rows.append(dict(algo=algo, control=other, delta=diff.sum(), lo=low, hi=high))
    pd.DataFrame(rows).to_csv(EVOLUTION / "history_intervals.csv", index=False)


if __name__ == "__main__":
    week_table = pd.read_csv(POLICY / "weekly_fixed.csv")
    effect_table(pd.read_parquet(POLICY / "predictions.parquet"), week_table)
    history_intervals()
    draw(week_table)
