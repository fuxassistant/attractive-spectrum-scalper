"""Exploratory robustness of the one-ounce ledgers to planned risk exposure.

The reference budget is the training median distance to structural invalidation.
At signal time this scales large exposures down, with a maximum of one ounce.
This is a fractional-ounce sensitivity analysis on the same execution decisions.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "research_results/adaptive_poi_route"
POLICIES = {
    "fixed_15": ("+$4 / −$2 / 15 мин", "#5a6873"),
    "poi_edge_clock": ("POI и ночной край", "#bd721e"),
    "trail_edge_session": ("Сопровождение после 1R", "#167360"),
    "selected": ("Обученный выбор / пропуск", "#a43c50"),
}


def risk_exposure(x):
    mark = x.decision_ask.where(x.side == 1, x.decision_bid)
    stop = x.edge - x.side * x.guard_distance
    risk = x.side * (mark - stop)
    if not (risk > 0).all():
        raise ValueError("non-positive structural risk at decision")
    reference = float(risk[x.split == "train"].median())
    return risk, reference, (reference / risk).clip(upper=1.)


def run():
    x = pd.read_parquet(OUT / "candidates.parquet")
    x["planned_risk"], ref, x["ounces"] = risk_exposure(x)
    ledger = pd.read_parquet(OUT / "account_ledger.parquet")
    ledger = ledger.merge(x[["candidate_id", "planned_risk", "ounces"]], validate="many_to_one")
    # Preserve WAIT and all days with no signal in every arm.
    days = pd.read_csv(OUT / "account_daily.csv")
    keys = ["split", "policy", "day"]
    cash = (ledger.pnl * ledger.ounces).groupby([ledger[k] for k in keys]).sum().rename("scaled_known_sum")
    days = days.merge(cash.reset_index(), how="left", on=keys, validate="one_to_one")
    days["scaled_net"] = days.scaled_known_sum.fillna(0.).where(days.unknown == 0)
    days.to_csv(OUT / "risk_daily.csv", index=False)
    summaries = []
    for (part, policy), group in days.groupby(["split", "policy"]):
        trades = ledger[(ledger.split == part) & (ledger.policy == policy)]
        summaries.append(dict(split=part, policy=policy, training_budget_usd=ref,
            submitted=len(trades), scaled_down=int((trades.ounces < 1.).sum()),
            median_oz=trades.ounces.median(), total_days=len(group), complete_days=group.scaled_net.count(),
            unscaled_on_complete=group.net.sum(), scaled_on_complete=group.scaled_net.sum(),
            scaled_full_net=group.scaled_net.sum() if group.scaled_net.notna().all() else np.nan,
            scaled_ex_best_5_days=group.scaled_net.sum() - group.scaled_net.nlargest(5).sum()))
    pd.DataFrame(summaries).to_csv(OUT / "risk_scores.csv", index=False)

    test = days[days.split == "test"]
    timing = pd.read_csv(OUT / "clock_days.csv").query("split == 'test' and arm == 'geometry_review'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios":[1.95, 1.]})
    for policy, (label, color) in POLICIES.items():
        series = test[test.policy == policy].sort_values("day")
        left.plot(pd.to_datetime(series.day), series.net.cumsum(skipna=False), label=label, color=color, lw=1.9)
    left.plot(pd.to_datetime(timing.day), timing.known_pnl.where(timing.unknown == 0).cumsum(skipna=False),
              label="Пересмотр по геометрии*", color="#6758a5", lw=1.6, ls="--")
    left.axhline(0, lw=.8, color="#555555")
    left.set_title("Счёт с одной позицией")
    left.set_ylabel("Накопленный результат, USD на 1 oz")
    left.legend(frameon=False, fontsize=8)
    left.tick_params(axis="x", labelrotation=24)
    test_x = x[x.split == "test"]
    vals = [test_x.planned_risk, test_x.poi_distance.dropna()]
    for v, color, label in zip(vals, ["#a43c50", "#bd721e"], ["До отмены у края", "До цели POI"]):
        ordered = np.sort(v)
        right.step(ordered, np.arange(1,len(v)+1)/len(v), label=label, color=color, lw=2)
    right.set_xscale("log")
    right.set_xticks([.5, 1, 2, 4, 8, 16, 32], labels=["0.5","1","2","4","8","16","32"])
    right.set_xlabel("Дистанция при сигнале, USD/oz")
    right.set_ylabel("Доля попыток с меньшей дистанцией")
    right.set_title("Где находились ориентиры")
    right.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (left,right):
        ax.grid(axis="y", color="#d5dadd", lw=.6)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("GC · выход из ночного диапазона · последующие даты", fontsize=15, x=.07, ha="left")
    fig.text(.07, .025, "* Пересмотр и выход у POI доступны только при опубликованной цели. Пустой день даёт 0.", fontsize=9)
    fig.tight_layout(rect=[.02,.07,.99,.96])
    fig.savefig(OUT / "comparison.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
