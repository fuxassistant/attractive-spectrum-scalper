"""Compare capped-return selection with the same number of proposals in each day and clock."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .return_risk_surface import OUT, SOURCE


def simulate(days, start, end, pnl, select, count):
    daily = np.zeros(count)
    orders = np.zeros(count, dtype=int)
    free = np.full(count, -1, dtype=np.int64)
    for i in np.flatnonzero(select):
        day = days[i]
        if start[i] < free[day] or not np.isfinite(daily[day]):
            continue
        daily[day] += pnl[i]
        orders[day] += 1
        free[day] = end[i]
    return daily, orders


def weeks(cash, days_to_week):
    result = np.zeros(days_to_week.max() + 1)
    np.add.at(result, days_to_week, cash)
    return result


def controls():
    risk = pd.read_parquet(SOURCE / "risk.parquet", columns=["day","split"])
    attrs = pd.read_parquet(SOURCE / "signals.parquet", columns=["bank","mode","radius","id","clock"])
    attrs = attrs.query("bank=='clock' and mode=='depth' and radius==2")[["id", "clock"]]
    df = pd.read_parquet(OUT / "forecasts.parquet").merge(attrs,on="id",validate="many_to_one")
    out = []
    for keys, rows in df[(df.cap == 4.) & (df["update"] == "weekly")].groupby(["features","target","split"]):
        rows = rows.sort_values(["signal","id"]).reset_index(drop=True)
        dates = pd.Index(sorted(risk.loc[risk.split == keys[2], "day"].unique()))
        week_number = pd.to_datetime(dates).to_period("W").factorize()[0]
        d = dates.get_indexer(rows.day)
        assert (d >= 0).all()
        t, stop, cash = rows.signal.to_numpy(), rows.end.to_numpy(dtype=np.int64), rows.pnl.to_numpy()
        chosen = rows.admitted.to_numpy()
        selected, orders = simulate(d, t, stop, cash, chosen, len(dates))
        observed = weeks(selected, week_number)
        groups = [(ix, chosen[ix].sum()) for ix in rows.groupby(["day","clock"]).indices.values()]
        rng = np.random.default_rng(2631)
        comparison = []
        for _ in range(512):
            random = np.zeros(len(rows),dtype=bool)
            for ix, count in groups:
                if count > 0:
                    random[rng.choice(ix, int(count), replace=False)] = True
            assert chosen.sum() == random.sum()
            v, n = simulate(d, t, stop, cash, random, len(dates))
            w = weeks(v, week_number)
            good = np.isfinite(observed+w)
            known = np.isfinite(v+selected)
            comparison.append((np.median(observed[good])-np.median(w[good]),
                             (selected[known]-v[known]).sum(), n.sum(), good.sum(), np.nanmedian(w)))
        delta, net_delta, counts, paired, rand_med = np.array(comparison).T
        out.append(dict(features=keys[0], target=keys[1], split=keys[2], offers=chosen.sum(),
                       fills=orders.sum(), known_days=np.isfinite(selected).sum(), net=np.nansum(selected),
                       known_weeks=np.isfinite(observed).sum(), median=np.nanmedian(observed),
                       draws=len(delta), random_fills=np.median(counts), random_week_median=np.median(rand_med),
                       paired_weeks_min=paired.min(), delta_median=np.median(delta), delta_net=np.median(net_delta),
                       placebo_as_good_week=(delta<=1e-8).sum(), placebo_as_good_sum=(net_delta<=1e-8).sum()))
    assert len(out) == 8, "Expected two feature sets, two targets and two temporal splits"
    pd.DataFrame(out).to_csv(OUT / "matched_admission.csv",index=False)


def picture():
    surface = pd.read_csv(OUT / "surface.csv").query("bank=='clock' and period=='test'")
    table = surface.pivot(index="adverse",columns="minutes",values="prob_low")
    fig, ax = plt.subplots(figsize=(8.6,5.15))
    fig.subplots_adjust(top=.78,bottom=.18,left=.185,right=.97)
    ax.imshow(table.to_numpy(), aspect="auto", vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(len(table.columns)),["2 мин","5 мин","10 мин","30 мин","До события"])
    ax.set_yticks(range(len(table.index)),["<1 USD","<2","<4","<8","<12","Любая"])
    ax.set_ylabel("Допустимая просадка")
    for i in range(len(table)):
        for j in range(len(table.columns)):
            value=table.iloc[i,j]
            ax.text(j,i,f"{100*value:.1f}%".replace(".",","),ha="center",va="center",
                    color="white" if value>.58 else "#152b44",fontsize=12)
    fig.suptitle("Сколько возвратов удалось бы дождаться", x=.065, y=.97, ha="left",fontsize=16,fontweight="bold")
    fig.text(.065,.86,"905 известных уходов на 2 USD. Доля возвратов в исходную полосу за указанное время.",
             ha="left",fontsize=10)
    fig.text(.065,.045,"В каждой клетке исходный знаменатель 905. Просадка измерена по стороне закрытия.\n"
             "В двух быстрых возвратах риск до исполнения неизвестен. В клетках с конечным лимитом показана нижняя граница.",fontsize=8.5)
    fig.savefig(OUT / "return_time_risk.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    controls()
    picture()
