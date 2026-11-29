"""Separate profit already booked from risk-controlled opportunity left after the exit."""
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("research_results/poi_exit_reentry")
OUTCOMES = ("loss", "flat", "profit")
ORDER = ("below_local", "local", "large", "unknown")


def bounds(successes, known, dates):
    """Paired day bootstrap of the conditional share among resolved examples."""
    daily = pd.DataFrame({"hit": successes, "known": known, "date": dates}).groupby("date").sum()
    if len(daily) < 2 or not daily.known.sum():
        return np.nan, np.nan
    rng = np.random.default_rng(27)
    draw = rng.integers(len(daily), size=(1000, len(daily)))
    n = daily.known.to_numpy()[draw].sum(axis=1)
    hits = daily.hit.to_numpy()[draw].sum(axis=1)
    return np.quantile(hits[n > 0] / n[n > 0], [.025, .975])


def classes(rows, prefix):
    one = rows[prefix + "clean_1r"]
    two = rows[prefix + "clean_2r"]
    four = rows[prefix + "clean_4r"]
    assert not ((four == 1) & ((one != 1) | (two != 1))).any()
    assert not ((two == 1) & (one != 1)).any()
    assert not ((one == 0) & ((two == 1) | (four == 1))).any()
    return np.select(
        [four == 1, (one == 1) & (four == 0), one == 0],
        ["large", "local", "below_local"], default="unknown")


def subsets(g):
    yield "all", "all", g
    for sign, part in g.groupby("parent_sign", sort=False):
        yield sign, "all", part
        for kind, subgroup in part.groupby("exit_kind", sort=False):
            yield sign, kind, subgroup


def summarize(rows, prefix):
    n = len(rows)
    large = rows[prefix + "clean_4r"]
    one = rows[prefix + "clean_1r"]
    two = rows[prefix + "clean_2r"]
    mark_r = rows.terminal_cash / rows.risk_unit
    mfe_r = rows.mfe / rows.risk_unit
    assert not (large.eq(1) & mfe_r.notna() & (mfe_r < 4 - 1e-8)).any()
    clean = rows.post_class != "unknown"
    held = large.eq(1) & mark_r.notna()
    counts = rows.post_class.value_counts().reindex(ORDER, fill_value=0)
    lo, hi = bounds(large.eq(1).to_numpy(), large.notna().to_numpy(), rows.date.to_numpy())
    return dict(
        origins=n, days=rows.date.nunique(), **counts.to_dict(),
        local_or_large_known=one.count(), local_or_large_hits=one.eq(1).sum(),
        two_r_known=two.count(), two_r_hits=two.eq(1).sum(),
        large_known=large.count(), large_share=large.mean(), ci_large_low=lo, ci_large_high=hi,
        large_lower_over_all=large.eq(1).sum() / n,
        large_upper_over_all=(large.eq(1).sum() + large.isna().sum()) / n,
        large_path_terminal_known=held.sum(), large_held_2r=(held & mark_r.ge(2)).sum(),
        mfe_known=mfe_r.count(), raw_mfe_4r=mfe_r.ge(4 - 1e-9).sum(),
        mfe_median_r=mfe_r.median() if mfe_r.notna().any() else np.nan,
        terminal_known=mark_r.count(), positive_terminal=mark_r.gt(0).sum(),
        mutually_exclusive_known=clean.sum())


def matrix(rows):
    """Parent realized size versus remaining opportunity; these are separate positions."""
    winners = rows[(rows.direction == "same") & (rows.parent_sign == "profit")].copy()
    winners["realized_band"] = np.select(
        [winners.realized_r >= 4 - 1e-9, winners.realized_r >= 1 - 1e-9],
        ["at_least_4r", "1_to_below_4r"], default="below_1r")
    tab = pd.crosstab(winners.realized_band, winners.post_class)
    return tab.reindex(index=["below_1r", "1_to_below_4r", "at_least_4r"],
                       columns=ORDER, fill_value=0).rename_axis(columns=None).reset_index()


def comparison(rows, prefix):
    """Perform the comparison only on paired resolved same/opposite hypotheses."""
    output = []
    for sign, part in rows.groupby("parent_sign"):
        for multiple in (1, 2, 4):
            by_side = part.pivot(index="origin_id", columns="direction", values=f"{prefix}clean_{multiple}r")
            dates = part.drop_duplicates("origin_id").set_index("origin_id").date.reindex(by_side.index)
            full = by_side.notna().all(axis=1)
            common = by_side[full].astype(bool)
            diff = common.same.astype(int) - common.opposite.astype(int)
            low, high = bounds(diff.to_numpy(), np.ones(len(diff)), dates[full].to_numpy())
            output.append(dict(parent_sign=sign, target_r=multiple, total=len(by_side),
                               paired=len(common), unknown=(~full).sum(),
                               same_only=(common.same & ~common.opposite).sum(),
                               opposite_only=(~common.same & common.opposite).sum(),
                               both=(common.same & common.opposite).sum(),
                               neither=(~common.same & ~common.opposite).sum(),
                               paired_same_minus_opposite=diff.mean(),
                               ci_low=low, ci_high=high))
    return output


def whole_episode(rows):
    """Preservation of an old profit or recovery of its cash loss on matched fills."""
    shared = ["origin_id", "date", "parent_cash", "parent_sign", "held_terminal"]
    base = rows[rows.direction == "same"][shared + ["terminal_cash"]].rename(columns={"terminal_cash": "new_same"})
    flip = rows[rows.direction == "opposite"][["origin_id", "terminal_cash"]].rename(columns={"terminal_cash": "new_opposite"})
    paired = base.merge(flip, on="origin_id", validate="one_to_one")
    stats = []
    for sign, group in paired.groupby("parent_sign"):
        common = group.dropna(subset=["held_terminal", "new_same", "new_opposite"])
        increments = {"close": np.zeros(len(common)),
                      "hold": common.held_terminal,
                      "add": common.held_terminal + common.new_same,
                      "reverse": common.new_opposite}
        for action, delta in increments.items():
            pnl = common.parent_cash + delta
            stats.append(dict(parent_sign=sign, action=action, all_origins=len(group), common_known=len(common),
                              unknown=len(group) - len(common), days=common.date.nunique(),
                              ends_positive=(pnl > 1e-8).sum(), ends_flat=(abs(pnl) <= 1e-8).sum(),
                              ends_negative=(pnl < -1e-8).sum(), improved=(delta > 1e-8).sum(),
                              sum_parent_cash=common.parent_cash.sum(), sum_after_action=pnl.sum()))
    return stats


def render_distribution(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    sample = summary[(summary.cohort == "joint_favorable") & (summary.unit == "parent_planned") &
                     (summary.exit_kind == "all")]
    colors = ["#d1d9da", "#72abc7", "#22665c", "#e8c78d"]
    labels = ["До +1R не дошло", "Локальный ход, +1R ≤ ход < +4R",
              "Крупный ход, от +4R", "Исход неизвестен"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for i, sign in enumerate(("profit", "loss")):
        for j, direction in enumerate(("same", "opposite")):
            ax = axes[i, j]
            group = sample[(sample.parent_sign == sign) & (sample.direction == direction)].sort_values("horizon_min")
            assert len(group) == 4
            y = np.arange(len(group))
            left = np.zeros(len(group))
            for color, name in zip(colors, ORDER):
                shares = 100 * group[name].to_numpy() / group.origins.to_numpy()
                ax.barh(y, shares, left=left, height=.66, color=color, edgecolor="white", linewidth=.7)
                for k, w in enumerate(shares):
                    if w >= 7:
                        ax.text(left[k] + w / 2, y[k], f"{w:.0f}%", ha="center", va="center",
                                color="white" if name == "large" else "#152932", size=9)
                left += shares
            result = "После прибыли" if sign == "profit" else "После убытка"
            side = "прежняя сторона" if direction == "same" else "разворот"
            ax.set_title(f"{result} · {side} · n={group.origins.iat[0]}", size=10, loc="left")
            ax.set_yticks(y, [f"{h} мин" for h in group.horizon_min])
            ax.set_xlim(0, 100)
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.tick_params(length=0)
    axes[0, 0].invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("Доля исходных выходов, %")
    fig.suptitle("Потенциал нового входа после закрытия позиции", fontsize=15, x=.07, ha="left")
    fig.text(.07, .91, "1R — плановый риск закрытой позиции. Оценивается первое касание цели до −1R.",
             size=10, color="#455661")
    fig.legend([Patch(facecolor=c) for c in colors], labels, ncol=2, frameon=False,
               loc="lower center", fontsize=9)
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.18, hspace=.42, wspace=.08)
    fig.savefig(OUT / "post_exit_distribution.png", dpi=160)
    plt.close(fig)


def main():
    origin_cols = ["origin_id", "date", "split", "g_risk", "width", "exit_kind", "parent_cash", "joint_favorable"]
    clean_cols = [f"{p}clean_{r}r" for p in ("", "parent_") for r in (1, 2, 4)]
    replay_cols = ["origin_id", "horizon_min", "direction", "mfe", "held_terminal", "terminal_cash"] + clean_cols
    origins = pd.read_parquet(OUT / "origins.parquet", columns=origin_cols)
    replay = pd.read_parquet(OUT / "replay.parquet", columns=replay_cols)
    assert origins.origin_id.is_unique
    assert not replay.duplicated(["origin_id", "horizon_min", "direction"]).any()
    assert set(replay.horizon_min.unique()) == {5, 15, 30, 60}
    assert set(replay.direction.unique()) == {"same", "opposite"}
    rows = replay.merge(origins, on="origin_id", validate="many_to_one")
    rows["parent_sign"] = np.select([rows.parent_cash < -1e-9, rows.parent_cash > 1e-9],
                                    [OUTCOMES[0], OUTCOMES[2]], default=OUTCOMES[1])
    cohorts = {
        "joint_favorable": rows.joint_favorable,
        "all_base_test_routes": (rows.split == "test") & (rows.width == 1),
    }
    summaries, matrices, paired, episodes = [], [], [], []
    for cohort, mask in cohorts.items():
        subset = rows.loc[mask].copy()
        n = origins.joint_favorable.sum() if cohort == "joint_favorable" else (
            (origins.split == "test") & (origins.width == 1)).sum()
        assert len(subset) == n * 8
        for unit, prefix in (("structural", ""), ("parent_planned", "parent_")):
            if cohort == "all_base_test_routes" and prefix:
                continue  # Identical units for all ordinary-stop comparator routes.
            subset["risk_unit"] = subset.g_risk * (subset.width if prefix else 1)
            subset["realized_r"] = subset.parent_cash / subset.risk_unit
            subset["post_class"] = classes(subset, prefix)
            for h, window in subset.groupby("horizon_min"):
                ids = dict(cohort=cohort, horizon_min=h, unit=unit)
                matrices.append(matrix(window).assign(**ids))
                paired.extend(dict(**ids, **record) for record in comparison(window, prefix))
                if unit == "structural":
                    episodes.extend(dict(cohort=cohort, horizon_min=h, **record) for record in whole_episode(window))
                for direction, group in window.groupby("direction"):
                    for sign, kind, sub in subsets(group):
                        summary = summarize(sub, prefix)
                        assert sum(summary[name] for name in ORDER) == summary["origins"]
                        summaries.append(dict(**ids, direction=direction, parent_sign=sign, exit_kind=kind,
                                              **summary))
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "post_exit_distribution.csv", index=False)
    pd.concat(matrices, ignore_index=True).to_csv(OUT / "prior_win_size_vs_continuation.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "continuation_vs_reversal.csv", index=False)
    pd.DataFrame(episodes).to_csv(OUT / "episode_profit_recovery.csv", index=False)
    render_distribution(summary)


if __name__ == "__main__":
    main()
