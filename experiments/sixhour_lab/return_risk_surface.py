"""Cost and time of the original physical return and causal predictions of capped executable returns."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2] / "research_results"
SOURCE = ROOT / "poi_reversal_cost"
OUT = ROOT / "sixhour_lab/return_budget"


def physical(risk):
    result = []
    for (period, bank), frame in risk.groupby(["split", "bank"]):
        known = frame[frame.status.isin(["RETURN", "NO_RETURN"])].copy()
        for minutes in [2, 5, 10, 30, np.inf]:
            for adverse in [1, 2, 4, 8, 12, np.inf]:
                returned = known.status.eq("RETURN")
                timely = returned & (known.wait_min <= minutes)
                missing = timely & known.mae.isna() & np.isfinite(adverse)
                # GC quotes are tick-valued; floating-point subtraction can leave exact $2 a few ulps below two.
                success = timely & (known.mae.round(8).lt(adverse) if np.isfinite(adverse) else True)
                result.append(dict(period=period, bank=bank, minutes=minutes, adverse=adverse, episodes=len(frame),
                    known_path=len(known), unknown_event=len(frame)-len(known), conditional_missing=missing.sum(),
                    successes=success.sum(), prob_low=success.mean(), prob_high=(success | missing).mean()))
    pd.DataFrame(result).to_csv(OUT / "surface.csv", index=False)


def feature_matrix(frame, local):
    cats = pd.get_dummies(frame[["clock", "kind"]].astype(str), dtype=float)
    cols = ["side", "remain", "minutes", "spread", "prior_visits"]
    if local:
        cols += ["flips", "range30", "drift30", "spread_change"]
    return pd.concat([frame[cols], cats], axis=1)


def predict(frame):
    records = []
    frame = frame.sort_values("signal").reset_index(drop=True)
    times = pd.to_datetime(frame.day).dt.to_period("W").dt.start_time
    apr = pd.Timestamp("2026-04-01")
    for cap, group in frame.groupby("cap"):
        for features in ["geometry", "with_quotes"]:
            x = feature_matrix(group, features == "with_quotes")
            period = times.loc[group.index]
            for update in ["frozen", "weekly"]:
                for week, indices in period[period >= pd.Timestamp("2026-03-30")].groupby(period).groups.items():
                    g = group.loc[indices]
                    g = g[g.day >= "2026-04-01"]
                    if g.empty:
                        continue
                    stop = apr if update == "frozen" else min(pd.Timestamp(g.day.min()), max(apr, week))
                    cutoff = stop.value
                    train = group[(group.signal < cutoff) & (group.end < cutoff) & (group.end >= group.signal)
                                  & group.pnl.notna()]
                    assert train.end.max() < g.signal.min()
                    for target in ["take", "cash"]:
                        estimator = LogisticRegression(C=.1, max_iter=300) if target == "take" else Ridge(alpha=40.)
                        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                              StandardScaler(), estimator)
                        y = train.status.eq("TAKE").astype(float) if target == "take" else train.pnl
                        model.fit(x.loc[train.index], y)
                        score = (lambda v:model.predict_proba(v)[:, 1]) if target == "take" else model.predict
                        thresh = np.quantile(score(x.loc[train.index]), .75)
                        value = score(x.loc[g.index])
                        rec = g[["id", "day", "split", "signal", "pnl", "end", "status"]].copy()
                        rec = rec.assign(cap=cap, features=features, update=update, target=target,
                            score=value, threshold=thresh, admitted=value >= thresh, signal_cutoff=cutoff,
                            train_latest=train.end.max(), training_mean=y.mean())
                        records.append(rec)
    out = pd.concat(records, ignore_index=True)
    assert (out.train_latest < out.signal).all()
    out.to_parquet(OUT / "forecasts.parquet", index=False)
    return out


def simulate(frame, dates):
    daily = pd.Series(0., index=dates)
    orders = pd.Series(0, index=dates)
    for day, rows in frame.sort_values(["signal", "id"]).groupby("day", sort=True):
        free = -1
        for row in rows.itertuples():
            if row.signal < free:
                continue
            orders[day] += 1
            if not np.isfinite(row.pnl):
                daily[day] = np.nan
                break
            daily[day] += row.pnl
            free = row.end
    w = daily.groupby(pd.to_datetime(daily.index).to_period("W")).agg(["size", "sum", "count"])
    net = w["sum"].where(w["count"] == w["size"]).dropna()
    return dict(known=daily.count(), calendar=len(dates), weeks=len(net), net=daily.sum(), week_median=net.median(),
                active=(orders>0).sum(), two=(orders>=2).sum(), orders=orders.sum(), positive=(net>0).sum(),
                without_best3=daily.sum()-daily.nlargest(3).sum())


def evaluate(scored, calendar):
    quality, accounts = [], []
    for keys, g in scored.groupby(["cap", "features", "update", "target", "split"]):
        cap, features, update, target, period = keys
        dates = sorted(calendar.loc[calendar.split == period, "day"].unique())
        y = g.dropna(subset=["pnl"])
        success = y.status.eq("TAKE")
        score = y.score.to_numpy()
        info = dict(cap=cap, features=features, update=update, target=target, period=period)
        quality.append(dict(**info, offers=len(g), measured=len(y), take_rate=success.mean(),
            auc=roc_auc_score(success, score), score_cash_correlation=y.score.corr(y.pnl),
            brier=brier_score_loss(success, score) if target == "take" else np.nan,
            base_brier=brier_score_loss(success, y.training_mean) if target == "take" else np.nan))
        for label, rows in [("all", g), ("past_top_quartile", g[g.admitted])]:
            accounts.append(dict(**info, rule=label, **simulate(rows, dates)))
    pd.DataFrame(quality).to_csv(OUT / "quality.csv", index=False)
    pd.DataFrame(accounts).to_csv(OUT / "accounts.csv", index=False)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    risks = pd.read_parquet(SOURCE / "risk.parquet")
    physical(risks)
    sf = pd.read_parquet(SOURCE / "signals.parquet").query("bank=='clock' and mode=='depth' and radius==2")
    cf = pd.read_parquet(SOURCE / "caps.parquet")
    d = sf.drop(columns=["returns"]).merge(cf[cf.cap.isin([2.,4.,8.])],
            on=["id", "day", "split", "signal"], validate="one_to_many")
    assert len(d) == len(sf) * 3
    with threadpool_limits(limits=1):
        scored = predict(d)
    evaluate(scored, risks)


if __name__ == "__main__":
    run()
