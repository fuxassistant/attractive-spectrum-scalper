"""Competing future quote moves after the original stop and three-observation signal."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_persistence.evaluate import LEARN_FEATURES, POSTSTOP_FEATURES
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, quotes
from experiments.poi_selfcrit_90.scores import day_interval


OUT = Path("research_results/poi_stop_evidence")
ARCHIVE = Path("research_results/poi_persistence")
FILLS = Path("research_results/poi_range_ssl/fills.parquet")
CLASSES = ["inside", "outside", "timeout"]
KEY = ["date", "episode_id", "decision_ns"]
GEOMETRY = ["side", "risk", "reclaimed", "wall_gap_r", "spread_now_r", "seconds_to_signal"]


def market_threshold(mid, wall, risk, kind):
    half_risk = .5 * risk
    return max(half_risk, abs(mid - wall) + .1) if kind == "wall" else half_risk


def first_event(t, bid, ask, when, until, support_end, side, width):
    """Executable-price landmarks only, without simulating a position or a fill."""
    end = min(until, support_end)
    origin = t.searchsorted(when, side="right") - 1
    if origin < 0 or support_end < when:
        raise ValueError("No decision-time support")
    mid = .5 * (bid[origin] + ask[origin])
    left = origin + 1
    right = t.searchsorted(end, side="right")
    up = bid[left:right] >= mid + width - 1.e-8
    down = ask[left:right] <= mid - width + 1.e-8
    hits = np.flatnonzero(up | down)
    if len(hits):
        k = hits[0]
        inside = up[k] if side == 1 else down[k]
        return ("inside" if inside else "outside"), int(t[left+k])
    return ("timeout" if end == until else "unknown"), int(end)


def original():
    return pd.read_parquet(ARCHIVE / "features_at_signal.parquet",
                           filters=[("latency_ms", "==", 100)])


def labels():
    sources = {r["date"]: r for r in json.loads((CACHE.parent / "sources.json").read_text())}
    fills = pd.read_parquet(FILLS, filters=[("latency_ms", "==", 100)],
                            columns=["episode_id", "paid", "seg", "support_end_ns"])
    rows = original().merge(fills, on="episode_id", validate="one_to_one")
    output = []
    for day, group in rows.groupby("date"):
        t, bid_nano, ask_nano, segment, _ = quotes(sources[day])
        for r in group.itertuples():
            origin = t.searchsorted(r.decision_ns, side="right") - 1
            assert t[origin] <= r.decision_ns and segment[origin] == r.seg >= 0
            last = t.searchsorted(min(r.support_end_ns, r.decision_ns + 90 * NS), side="right")
            assert np.all(segment[origin:last] == r.seg)
            sample = slice(origin, last)
            times = t[sample]
            bid = bid_nano[sample] / NS
            ask = ask_nano[sample] / NS
            mid = .5 * (bid[0] + ask[0])
            assert abs((mid - r.paid)*r.side/r.risk - r.wall_gap_r) < 1e-6
            for kind in ["local", "wall"]:
                width = market_threshold(mid, r.paid, r.risk, kind)
                for horizon in [30, 90]:
                    state, resolved = first_event(times, bid, ask, r.decision_ns,
                        r.decision_ns + horizon * NS, r.support_end_ns, r.side, width)
                    output.append(dict(episode_id=r.episode_id, date=day, decision_ns=r.decision_ns,
                        signal=r.signal, side=r.side, market=kind, horizon=horizon, state=state,
                        label_ns=resolved, elapsed_s=(resolved-r.decision_ns)/NS,
                        mid=mid, wall=r.paid, width=width, risk=r.risk,
                        upper=mid+width, lower=mid-width))
    frame = pd.DataFrame(output)
    assert len(frame) == 4*len(rows) and not frame.duplicated(KEY+["market","horizon"]).any()
    frame.to_parquet(OUT / "technical_labels.parquet", index=False)


def fit_scores():
    from .features import FEATURE_COLUMNS

    source = pd.read_parquet(OUT / "technical_labels.parquet")
    previous = original()[KEY + LEARN_FEATURES + POSTSTOP_FEATURES]
    post = pd.read_parquet(OUT / "features.parquet")[KEY + list(FEATURE_COLUMNS)]
    inputs = previous.merge(post, on=KEY, validate="one_to_one")
    assert len(inputs) == len(previous) == len(post)
    examples = source.merge(inputs, on=KEY, validate="many_to_one", suffixes=("", "_input"))
    assert len(examples) == len(source)
    for field in ["side", "risk"]:
        np.testing.assert_allclose(examples[field], examples[field + "_input"])
    old = LEARN_FEATURES + POSTSTOP_FEATURES
    new = list(FEATURE_COLUMNS)
    arms = {"prior": [], "geometry": GEOMETRY, "old": old, "post": new,
            "geometry_post": GEOMETRY + new, "combined": old + new}
    observed = examples[examples.state.isin(CLASSES)].copy()
    observed["y"] = pd.Categorical(observed.state, categories=CLASSES).codes
    records = []
    for (market, horizon), g in observed.groupby(["market", "horizon"]):
        for fold, fit_end, eval_end in [("may", "2026-05-01", "2026-06-01"),
                                       ("later", "2026-06-01", "2026-09-02")]:
            train = g[g.date < fit_end]
            test = g[(g.date >= fit_end) & (g.date < eval_end)]
            for name, fields in arms.items():
                if fields and train.y.nunique() > 1:
                    model = HistGradientBoostingClassifier(max_iter=16, max_leaf_nodes=3,
                            learning_rate=.08, min_samples_leaf=20, l2_regularization=3,
                            early_stopping=False, random_state=730)
                    model.fit(train[fields], train.y)
                    p = np.zeros((len(test), len(CLASSES)))
                    p[:, model.classes_] = model.predict_proba(test[fields])
                else:
                    prior = np.bincount(train.y, minlength=3) / len(train)
                    p = np.tile(prior, (len(test), 1))
                # Give an unseen outcome finite loss using the same half-count per class in every arm.
                p = (len(train) * p + .5) / (len(train) + .5 * len(CLASSES))
                data = test[KEY + ["signal", "side", "horizon", "market", "state", "y"]].copy()
                data[["p_inside", "p_outside", "p_timeout"]] = p
                y = test.y.to_numpy()
                data["brier"] = ((p - np.eye(3)[y])**2).sum(axis=1)
                data["logloss"] = -np.log(p[np.arange(len(y)), y])
                p_hit = p[:, :2].sum(axis=1)
                data["activity_logloss"] = -np.log(np.where(y == 2, p[:, 2], p_hit))
                data["direction_logloss"] = np.where(y == 2, np.nan,
                    -np.log(p[np.arange(len(y)), y] / p_hit))
                np.testing.assert_allclose(data.logloss, data.activity_logloss + data.direction_logloss.fillna(0))
                data["match"] = p.argmax(axis=1) == y
                data["arm"], data["fold"], data["n_train"] = name, fold, len(train)
                records.append(data)
    predictions = pd.concat(records, ignore_index=True)
    predictions.to_parquet(OUT / "technical_predictions.parquet", index=False)
    periods = {
        "may": predictions.fold.eq("may"),
        "late": predictions.fold.eq("later"),
        "atlas_8w": (predictions.date >= "2026-07-06") & (predictions.date < "2026-08-31")
    }
    metrics, pairs = [], []
    for name, subset in periods.items():
        for (market, horizon), group in predictions[subset].groupby(["market", "horizon"]):
            context = dict(period=name, market=market, horizon=horizon)
            for arm, g in group.groupby("arm"):
                metrics.append(dict(**context, arm=arm, train=g.n_train.iloc[0],
                    n=len(g), days=g.date.nunique(), brier=g.brier.mean(),
                    logloss=g.logloss.mean(), accuracy=g.match.mean(),
                    hit=g.direction_logloss.count(), activity_logloss=g.activity_logloss.mean(),
                    direction_logloss=g.direction_logloss.mean()))
            for metric in ["logloss", "brier", "activity_logloss", "direction_logloss"]:
                pivot = group.pivot(index=["date", "episode_id"], columns="arm", values=metric)
                for candidate, comparator in [("geometry","prior"), ("old","prior"), ("post","prior"),
                                              ("combined","old"), ("combined","geometry"),
                                              ("geometry_post","geometry")]:
                    delta = (pivot[candidate] - pivot[comparator]).reset_index(name="loss")
                    delta = delta.dropna(subset=["loss"])
                    lo, hi = day_interval(delta.loss, delta.date)
                    pairs.append(dict(**context, candidate=candidate, comparator=comparator,
                        metric=metric, n=len(delta), delta=delta.loss.mean(), lo=lo, hi=hi))
    pd.DataFrame(metrics).to_csv(OUT / "technical_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "technical_comparisons.csv", index=False)
    source = source.assign(period=np.where(source.date < "2026-05-01", "april",
                                           np.where(source.date < "2026-06-01", "may", "late")))
    subset = source[(source.date >= "2026-07-06") & (source.date < "2026-08-31")].copy()
    subset["period"] = "atlas_8w"
    support = pd.concat([source, subset]).groupby(["period", "market", "horizon", "signal", "state"])
    support.agg(n=("episode_id","size"), days=("date","nunique"),
                median_s=("elapsed_s", "median")).to_csv(OUT / "technical_support.csv")


def verify_raw_examples():
    meta = json.loads((CACHE.parent / "sources.json").read_text())
    sources = {row["date"]: row["key"] for row in meta}
    all_rows = pd.read_parquet(OUT / "technical_labels.parquet")
    ids = (all_rows[KEY].drop_duplicates().sort_values(KEY)
           .sample(12, random_state=821).episode_id)
    receipt = []
    for eid, g in all_rows[all_rows.episode_id.isin(ids)].groupby("episode_id"):
        event = g.iloc[0]
        t0 = int(event.decision_ns)
        path = ROOT / "market" / sources[event.date] / "quotes.parquet"
        book = pq.read_table(path, columns=["available_ns","bid_nano","ask_nano","valid","epoch"],
                 filters=[("available_ns",">=",t0-15*NS),("available_ns","<=",t0+90*NS)]).to_pandas()
        # Independently collapse timestamp ties in the canonical publication order.
        valid = book.groupby("available_ns", sort=False).valid.all()
        epochs = book.groupby("available_ns", sort=False).epoch.nunique()
        assert valid.all() and epochs.eq(1).all()
        book = book.drop_duplicates("available_ns", keep="last").set_index("available_ns")
        before = book.loc[:t0].iloc[-1]
        assert book.epoch.nunique() == 1 and np.diff(book.index).max() <= 15*NS
        mid2 = int(before.ask_nano + before.bid_nano)
        for r in g.itertuples():
            after = book.loc[t0+1:t0+r.horizon*NS]
            half_risk = round(r.risk * NS)
            wall_distance = abs(mid2-2*round(r.wall*NS)) + 200_000_000
            width2 = max(half_risk, wall_distance) if r.market == "wall" else half_risk
            up = after[2*after.bid_nano >= mid2+width2]
            down = after[2*after.ask_nano <= mid2-width2]
            events = [(int(s.index[0]), d) for s, d in [(up,1),(down,-1)] if len(s)]
            if events:
                stamp, direction = min(events)
                state = "inside" if direction == r.side else "outside"
            else:
                state, stamp = "timeout", t0+r.horizon*NS
            assert (state, stamp) == (r.state, r.label_ns)
            receipt.append(dict(episode_id=eid, market=r.market, horizon=r.horizon,
                                raw_publications=len(after), label=state, timestamp=stamp))
    (OUT / "technical_raw_audit.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    support = pd.read_csv(OUT / "technical_support.csv")
    counts = support.query("period=='late' and market=='wall' and horizon==90").pivot(
        index="signal", columns="state", values="n").reindex(["acceptance", "reclaim"])
    comparisons = pd.read_csv(OUT / "technical_comparisons.csv")
    metrics = comparisons.query("period=='late' and market=='wall' and horizon==90")
    fig, (left, right) = plt.subplots(2, 1, figsize=(9.2, 7.7), layout="constrained",
                                      gridspec_kw={"height_ratios":[.8, 1.3]})
    fig.suptitle("Первая граница за 90 секунд после сигнала", size=17, weight="bold")
    left.set_title("Наблюдался bid на верхней границе или выше, либо ask на нижней или ниже", size=11)
    offset = np.zeros(2)
    for field, color, name in [("inside","#34796e","В сторону коридора"),
                                 ("outside","#a55736","Наружу"),("timeout","#939d9d","Таймаут")]:
        share = counts[field] / counts.sum(axis=1)
        left.barh([0, 1], share, left=offset, color=color, label=name, height=.58)
        for k, value in enumerate(counts[field]):
            left.text(offset[k]+share.iloc[k]*.5, k, str(value), color="white",
                      ha="center", va="center", size=10, weight="bold")
        offset += share.to_numpy()
    totals = counts.sum(axis=1)
    left.set_yticks([0,1], [f"Была цена снаружи\n{totals.iloc[0]} сигнала",
                            f"Был возврат\n{totals.iloc[1]} сигнала"])
    left.invert_yaxis()
    left.set_xlim(0, 1)
    left.set_xticks([])
    left.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5,-.38), frameon=False)
    right.set_title("Изменение ошибки на 65 датах после обучения. Левее нуля — лучше", size=11)
    names = ["Все три исхода", "Будет достигнута граница", "Сторона при достижении"]
    for offset, pair, color, caption in [(-.14, ("geometry","prior"), "#3d7276","Геометрия и время к константе"),
                (.14, ("geometry_post","geometry"), "#ac6339","Добавить путь после стопа к геометрии")]:
        block = metrics[(metrics.candidate == pair[0]) & (metrics.comparator == pair[1])].set_index("metric")
        block = block.loc[["logloss", "activity_logloss", "direction_logloss"]]
        right.errorbar(block.delta, np.arange(3) + offset,
              xerr=np.vstack([block.delta - block.lo, block.hi - block.delta]),
              fmt="o", capsize=3, label=caption, color=color)
    right.axvline(0, color="#666", lw=.9)
    right.set_yticks(range(3), names)
    right.set_ylim(2.55,-.55)
    right.set_xlabel("Разница log loss с 95% интервалом по торговым датам")
    right.legend(loc="lower left", bbox_to_anchor=(0,-.38), frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "technical_summary.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("labels", "fit", "audit", "all"))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    if phase in ("all", "labels"):
        labels()
    if phase in ("all", "fit"):
        with threadpool_limits(2):
            fit_scores()
    if phase in ("all", "audit"):
        verify_raw_examples()
        figure()


if __name__ == "__main__":
    main()
