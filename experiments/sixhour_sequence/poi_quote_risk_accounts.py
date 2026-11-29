"""Compare a predeclared stress veto with the identical number of random vetoes per day."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .evaluate import select_account, weekly_view
from .macro_compute import calendar, trade_inputs
from .poi_quote_risk_fit import FLOOR, TARGETS


REPLICATES = 100


def systems():
    original = trade_inputs().query("system=='close'").rename(columns={"base":"pnlX", "base_end":"endX"})
    fields = ["id", "day", "signal", "pnlX", "endX"]
    system = {"initial_return": ("initial", original[fields])}
    path = pd.read_parquet(OUT / "touch_races.parquet")
    g = path[path.anchor.eq("actual_mid") & path.radius.eq(3)]
    for arm in ["continuation", "recoil"]:
        system["touch_"+arm] = ("touch", g.rename(columns={arm:"pnlX", "end":"endX"})[fields])
    return system


def play(signal, pnl, end, excluded):
    free = -1
    total = 0.
    orders = 0
    for i, when in enumerate(signal):
        if excluded[i] or when < free:
            continue
        orders += 1
        total += pnl[i]
        if not np.isfinite(pnl[i]):
            break
        free = end[i]
    return total, orders


def run(cadence):
    cal = calendar()
    dates = cal.loc[cal.day.ge(FLOOR)].set_index("day")
    predictions = pd.read_parquet(OUT / "poi_quote_risk_predictions.parquet")
    base_cadence = "frozen" if cadence == "daily_rank20" else cadence
    primary = predictions[predictions.target.eq(TARGETS[0]) & predictions.model.eq("main") &
                          predictions.cadence.eq(base_cadence)].copy()
    if cadence == "daily_rank20":
        limits=[]
        all_days=cal.day.tolist()
        for stage,g in primary.groupby("stage"):
            for day in dates.index:
                i=all_days.index(day)
                past=all_days[max(0,i-20):i]
                old=g[g.day.isin(past) & g.p.notna()]
                assert not len(old) or old.day.max()<day
                mask=primary.stage.eq(stage)&primary.day.eq(day)
                cutoff=float(old.p.quantile(.9)) if len(old)>=40 else float(g.gate.dropna().iat[0])
                primary.loc[mask,"gate"]=cutoff
                limits.append(dict(stage=stage,day=day,first_prior=past[0],last_prior=past[-1],
                                   known_scores=len(old),cutoff=cutoff))
        pd.DataFrame(limits).to_csv(OUT/"poi_quote_risk_daily_rank20_thresholds.csv",index=False)
    primary=primary[primary.day.ge(FLOOR)]
    accounts, summary, weeks, effect = [], [], [], []
    for name, (stage, tape) in systems().items():
        fixed = primary[primary.stage.eq(stage)][["id", "p", "gate"]]
        table = tape[tape.day.ge(FLOOR)].merge(fixed, on="id", validate="one_to_one", how="left")
        assert len(table)==len(fixed)
        marked = table.p.gt(table.gate)
        table["blocked"] = marked
        table.sort_values(["day", "signal", "id"], inplace=True)
        base_ledger, expected = select_account(tape[tape.day.ge(FLOOR)], dates.index, "X")
        paths = ["baseline", "risk_veto", *["null_"+str(i) for i in range(REPLICATES)]]
        rng = np.random.default_rng(84283 if stage=="initial" else 84284)
        stream = {}
        for day in dates.index:
            segment = table[table.day.eq(day)]
            p = segment.pnlX.to_numpy()
            end = segment.endX.to_numpy(dtype=np.int64)
            signal = segment.signal.to_numpy(dtype=np.int64)
            stop = segment.blocked.to_numpy()
            enabled = np.flatnonzero(segment.p.notna().to_numpy())
            masks = [np.zeros(len(segment), dtype=bool), stop.copy()]
            for i in range(REPLICATES):
                mask = np.zeros(len(segment), dtype=bool)
                if stop.any():
                    mask[rng.choice(enabled, size=int(stop.sum()), replace=False)] = True
                masks.append(mask)
            for arm, mask in zip(paths, masks):
                if arm != "baseline":
                    assert mask.sum() == stop.sum()
                cash, n = play(signal, p, end, mask)
                if arm=="baseline":
                    np.testing.assert_allclose(cash, expected.loc[day,"cash"], equal_nan=True)
                    assert n==expected.loc[day,"orders"]
                stream[(day, arm)] = dict(day=day, system=name, arm=arm, split=dates.loc[day,"split"],
                    candidates=len(segment), veto=int(mask.sum()), cash=cash, orders=n)
        d = pd.DataFrame(stream.values())
        accounts.append(d)
        for split, dates_part in [("all", dates), *list(dates.groupby("split"))]:
            scope = d[d.day.isin(dates_part.index)]
            cash = scope.pivot(index="day", columns="arm", values="cash").sort_index()
            orders = scope.pivot(index="day", columns="arm", values="orders").sort_index()
            valid = cash.notna().all(axis=1)
            base = cash.baseline
            for arm in paths:
                look = cash[arm]
                paired = base.notna() & look.notna()
                frame = pd.DataFrame(dict(cash=look.where(valid), orders=orders[arm]))
                w = weekly_view(frame)
                strict = w[w.full_calendar].dropna(subset=["cash"])
                for period, row in strict.iterrows():
                    weeks.append(dict(system=name, split=split, arm=arm, week=str(period), cash=row.cash,
                                      orders=row.orders))
                summary.append(dict(system=name, split=split, arm=arm, days=len(cash), known=look.count(),
                    pair_known=paired.sum(), pair_gain=(look[paired]-base[paired]).sum(),
                    common_known=valid.sum(), common_net=look[valid].sum(), common_gain=(look[valid]-base[valid]).sum(),
                    orders=int(orders[arm].sum()), common_active=orders.loc[valid,arm].gt(0).sum(),
                    days_ge_two=orders[arm].ge(2).sum(), complete_weeks=len(strict),
                    positive_weeks=strict.cash.gt(1.e-8).sum(), weekly_median=strict.cash.median()))
    all_s = pd.DataFrame(summary)
    for (system, split), g in all_s.groupby(["system", "split"]):
        null = g[g.arm.str.startswith("null_")]
        actual = g[g.arm.eq("risk_veto")].iloc[0]
        base = g[g.arm.eq("baseline")].iloc[0]
        for field in ["common_gain", "weekly_median", "orders"]:
            dist = null[field]
            effect.append(dict(system=system, split=split, metric=field, actual=actual[field],
                baseline=base[field], null_p05=dist.quantile(.05), null_median=dist.median(),
                null_p95=dist.quantile(.95), null_equal_better=(dist>=actual[field]-1.e-8).sum(),
                common_days=int(actual.common_known), paired_days=int(actual.pair_known)))
    prefix = "poi_quote_risk" if cadence == "frozen" else "poi_quote_risk_"+cadence
    all_s.to_csv(OUT / (prefix+"_accounts.csv"), index=False)
    pd.DataFrame(effect).to_csv(OUT / (prefix+"_controls.csv"), index=False)
    pd.concat(accounts, ignore_index=True).to_parquet(OUT / (prefix+"_account_days.parquet"), index=False)
    pd.DataFrame(weeks).to_csv(OUT / (prefix+"_account_weeks.csv"), index=False)


if __name__=="__main__":
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument("--cadence",choices=["frozen","weekly","daily_rank20"])
    selected=args.parse_args().cadence
    for cadence in ([selected] if selected else ["frozen","weekly"]):
        run(cadence)
