"""Weekly management at 15 minutes, evaluated on the actual occupied account."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "evaluation"))
import evaluate

TERMS = np.array([15, 30, 45])
NS = 1_000_000_000


def features(bank, act):
    data = pd.DataFrame(index=bank.index)
    for field in ["move", "earlier", "recent", "flow", "vwap_distance"]:
        data[field] = bank[field] * act
    data["best"] = np.where(act == 1, bank.high, -bank.low)
    data["worst"] = np.where(act == 1, bank.low, -bank.high)
    data["giveback"] = data.best - data.move
    data["liquidation_now"] = data.move - (bank.spread + bank.entry_spread)/2
    for field in ["recent_range", "efficiency", "spread", "scale", "confirmation"]:
        data[field] = bank[field]
    for field in ["contracts", "recent_contracts", "effort", "age_5"]:
        data[field] = np.log1p(bank[field])
    data["market_side"] = bank.side * act
    data["relative"] = act
    data["alignment"] = bank.alignment_5
    time = pd.to_datetime(bank.entry_ns + 900 * NS, unit="ns", utc=True)
    hour = time.dt.tz_convert("America/New_York").dt.hour
    data["hour_sin"] = np.sin(2 * np.pi * hour/24)
    data["hour_cos"] = np.cos(2 * np.pi * hour/24)
    return data


def fit(bank):
    live = bank[bank.alive]
    r = []
    for side, column in [(1, "f"), (-1, "i")]:
        tmp = features(live, side)
        tmp["origin"] = live.origin_id
        tmp["week"] = live.fold_id
        tmp["maturity"] = live.entry_ns + 2701*NS
        for term in TERMS[1:]:
            tmp[f"gain_{term}"] = live[f"{column}_{term}"] - live[f"{column}_15"]
        r.append(tmp)
    records = pd.concat(r, ignore_index=True)
    fields = features(live, 1).columns.tolist()
    predictions, counts = [], []
    for week, frame in records[records.week.ge(0)].groupby("week"):
        cutoff = bank.loc[bank.fold_id.eq(week),"signal_ns"].min()
        hist = records[(records.week < week) & (records.maturity < cutoff)]
        output = frame[["origin", "relative", "week"]].copy()
        for term in TERMS[1:]:
            col = f"gain_{term}"
            known = hist[hist[col].notna()]
            assert len(known) > 100
            model = HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=7,
                     learning_rate=.06, min_samples_leaf=35, l2_regularization=4.,
                     early_stopping=False, random_state=20261124)
            model.fit(known[fields], known[col].clip(-15, 15))
            output[f"ev_{term}"] = model.predict(frame[fields])
            counts.append(dict(fold=week,minutes=int(term),known=len(known),evaluated=len(frame),
                               train_maturity=int(known.maturity.max()),first_signal=int(cutoff)))
        predictions.append(output)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_parquet(HERE / "decisions.parquet", index=False)
    pd.DataFrame(counts).to_csv(HERE / "training.csv", index=False)
    return pred


def account(data, act, limits, keep_all=False):
    """The frozen pool is the causal stream of signals eligible under original Re500 positions."""
    values = np.stack([np.where(act == 1, data[f"f_{n}"], data[f"i_{n}"]) for n in TERMS], axis=1)
    ends = data[[f"end_{n}" for n in TERMS]].to_numpy()
    signal, enter = data.signal_ns.to_numpy(), data.entry_ns.to_numpy()
    free = -1
    rows = []
    for j, term in enumerate(limits):
        if not keep_all and signal[j] < free:
            continue
        k = np.searchsorted(TERMS, term)
        end = ends[j,k]
        if end < 0:
            end = signal[j]+901*NS if term == 15 else enter[j]+term*60*NS+NS
        free = end
        rows.append((j, values[j,k], values[j,0], term, free))
    out = pd.DataFrame(rows, columns=["j","cash","old","term","end"]).set_index("j")
    out["week"] = data.fold_id.to_numpy()[out.index]
    out["origin_id"] = data.origin_id.to_numpy()[out.index]
    return out


def main():
    raw = pd.read_parquet(HERE / "states.parquet")
    with threadpool_limits(1):
        preds = fit(raw)
    data = raw[raw.fold_id.ge(0)].sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    decisions = []
    for arch in ["lstm", "ssd"]:
        pred = pd.read_parquet(HERE.parent / "models" / f"{arch}_5" / "predictions.parquet",
                               columns=["origin_id","p_follow"]).set_index("origin_id")
        decisions.append((arch, np.where(pred.loc[data.origin_id,"p_follow"] >= .5,1,-1)))
    decisions.append(("constant_inverse", -np.ones(len(data), dtype=int)))
    result, weekly, regimes = [], [], []
    common = data[[f"f_{n}" for n in TERMS]].notna().all(axis=1)
    rate = pd.Series(np.select([data.recent_range.le(2), data.efficiency.le(.20)],
                               ["compressed","choppy"], "moving"), index=data.index)
    for side_name, act in decisions:
        z = data[["origin_id"]].assign(act=act).merge(preds, left_on=["origin_id","act"],
                    right_on=["origin","relative"], how="left",validate="one_to_one")
        live = data.alive.to_numpy()
        assert np.array_equal(z.ev_30.notna(), live)
        extra = z[["ev_30","ev_45"]].fillna(-1000).to_numpy()
        best = 30+15*extra.argmax(axis=1)
        limit = np.where(live & (extra.max(axis=1) >= .25), best, 15)
        rules = {"close15":np.full(len(data),15), "extend30":np.where(live,30,15),
                 "extend45":np.where(live,45,15), "learned":limit}
        source = account(data,act,rules["close15"])
        assert len(source) == 14801 and source.cash.count() == 13015
        if side_name == "lstm":
            assert np.isclose(source.cash.sum(), -5478.2)
        for name, limits in rules.items():
            trades = account(data,act,limits)
            own_diff = trades.cash - trades.old
            week = trades.groupby("week").cash.sum().reindex(range(44),fill_value=0.)
            base_week = source.groupby("week").cash.sum().reindex(range(44),fill_value=0.)
            paired = account(data,act,limits,keep_all=True).loc[common]
            change = paired.groupby("week").apply(lambda g: (g.cash-g.old).sum(), include_groups=False)
            lo,hi=evaluate.ci(week-base_week)
            plo,phi=evaluate.ci(change.reindex(range(44),fill_value=0.))
            result.append(dict(arch=side_name,rule=name,slots=len(trades),known=trades.cash.count(),
                          unknown=trades.cash.isna().sum(),held_longer=(trades.term>15).sum(),net=trades.cash.sum(),
                          delta_own_calendar=(week-base_week).sum(),lo=lo,hi=hi,old_value_of_displaced=source.loc[~source.index.isin(trades.index),"cash"].sum(),
                          matched_known=len(paired),matched_delta=change.sum(),matched_lo=plo,matched_hi=phi,
                          change_on_previously_red=own_diff[trades.old<0].sum(),change_on_previously_green=own_diff[trades.old>=0].sum(),
                          unknown_with_known_old=(trades.old.notna() & trades.cash.isna()).sum()))
            weekly.append(week.rename("net").to_frame().assign(arch=side_name,rule=name))
            if name != "close15":
                for regime in ["compressed","choppy","moving"]:
                    mask=live & common & rate.eq(regime)
                    g=paired.loc[paired.index.isin(np.flatnonzero(mask))]
                    gain=g.cash-g.old
                    regimes.append(dict(arch=side_name,rule=name,regime=regime,n=len(g),changed=(g.term>15).sum(),
                                        delta=gain.sum(),mean=gain.mean(),later_plus_1=gain.ge(1).sum(),
                                        later_minus_1=gain.le(-1).sum(),earlier_negative_now_positive=((g.old<0)&(g.cash>0)).sum()))
    pd.DataFrame(result).to_csv(HERE/"accounts.csv",index=False)
    pd.concat(weekly).to_csv(HERE/"weeks.csv")
    pd.DataFrame(regimes).to_csv(HERE/"regimes.csv",index=False)
    print(pd.DataFrame(result).query("arch=='lstm'")[["rule","known","held_longer","net","delta_own_calendar","lo","hi","matched_delta"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
