"""Select an exit contract at a published overnight-edge acceptance.

The model predicts fixed_15 net on one ounce and paired net advantages for
other exits. All features are decision-time measurements. Each session starts
flat and admits one position at a time. The synthetic shifted POI is reserved
for a control. This module reads prepared candidates and never reconstructs a
future target from a feature.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "research_results/adaptive_poi_route"
BASE = "fixed_15"
ARMS = (BASE, "fixed_clock", "poi_clock", "edge_clock", "poi_edge_clock",
        "poi_edge_session", "trail_edge_session")
PLACEBO = "shifted_edge_clock"
LATENCY_NS = 100_000_000
CAL_START = "2026-04-01"
TEST_START = "2026-06-01"
ALPHA = 50.
SEED = 20261128


def split_dates(days):
    return np.where(days < CAL_START, "train", np.where(days < TEST_START, "cal", "test"))


def eligibility(x, arm):
    deadline = x.next_clock_ns if arm.endswith("_clock") else x.close_ns
    allowed = (deadline > x.signal_ns + LATENCY_NS) & (x.close_ns > x.signal_ns + LATENCY_NS)
    if arm.startswith("poi_"):
        allowed &= np.isfinite(x.poi_target)
    if arm == PLACEBO:
        allowed &= np.isfinite(x.shifted_target)
    return allowed.to_numpy(dtype=bool)


def features(x):
    """Small prespecified design. ATM price levels themselves are never fit."""
    f = pd.DataFrame(index=x.index)
    f["side"] = x.side
    f["prior_attempts_log"] = np.log1p(x.attempt.clip(lower=1) - 1)
    f["accept_latency_log_s"] = np.log1p(x.accept_seconds.clip(lower=0))
    f["night_width_log_usd"] = np.log1p(x.night_width.clip(lower=0))
    f["distance_outside_edge_usd"] = x.distance_edge
    f["time_since_london_h"] = x.minutes_from_london / 60.
    f["time_to_clock_log_min"] = np.log1p(x.minutes_to_clock.clip(lower=0))
    f["range5_log_usd"] = np.log1p(x.x_range5_usd.clip(lower=0))
    f["path_efficiency5"] = x.x_efficiency5
    f["day_progress_toward_side_atr"] = x.side * x.x_utc_change_atr
    f["london_progress_toward_side_atr"] = x.side * x.x_london_change_atr
    f["spread_usd"] = x.spread
    f["spread_churn_log_s"] = np.log1p(x.x_spread_churn_s.clip(lower=0))
    f["renko2_signed_net"] = x.side * x.x_renko2_net_5m
    f["near_price_fraction"] = x.x_dwell5_s / 300.
    f["poi_distance_to_guard"] = x.poi_distance / x.guard_distance.where(x.guard_distance > 0)
    f["poi_prior_days_log"] = np.log1p(x.poi_days.clip(lower=0))
    return f.replace([np.inf, -np.inf], np.nan)


def train_ridge(f, target, selected, days):
    part = f.loc[selected]
    if len(part) < 30 or days[selected].nunique() < 5:
        return None
    median = part.median().fillna(0.)
    raw = part.fillna(median)
    mean = raw.mean()
    sd = raw.std(ddof=0).replace(0., 1.)
    normalized = ((raw - mean) / sd).clip(-5., 5.)
    z = pd.concat([normalized, part.isna().astype(float).add_suffix("__missing")], axis=1)
    model = Ridge(alpha=ALPHA)
    model.fit(z, target.loc[selected])
    return dict(columns=part.columns.tolist(), median=median.to_dict(), mean=mean.to_dict(),
                scale=sd.to_dict(), coefficients=dict(zip(z.columns, model.coef_.tolist())),
                intercept=float(model.intercept_), n=len(part), days=int(days[selected].nunique()))


def predict_ridge(f, spec):
    raw = f.fillna(pd.Series(spec["median"]))
    norm = ((raw - pd.Series(spec["mean"])) / pd.Series(spec["scale"])).clip(-5., 5.)
    z = pd.concat([norm, f.isna().astype(float).add_suffix("__missing")], axis=1)
    return z.to_numpy() @ pd.Series(spec["coefficients"])[z.columns].to_numpy() + spec["intercept"]


def fit_predict(x, y, columns=None):
    f = features(x)
    if columns is not None:
        f = f.loc[:, columns]
    cutoff_ns = pd.Timestamp(CAL_START, tz="UTC").value
    mature = y.known & y.exit_ns.lt(cutoff_ns)
    cash = y.pnl.where(mature).unstack("arm").reindex(x.candidate_id)
    cash.index = x.index
    training = x.day.lt(CAL_START)
    pred = pd.DataFrame(index=x.index)
    models = {}
    for arm in ARMS:
        target = cash[BASE] if arm == BASE else cash[arm] - cash[BASE]
        keep = training & target.notna() & eligibility(x, arm)
        spec = train_ridge(f, target, keep, x.day)
        models[arm] = spec
        if spec is None:
            if arm == BASE:
                raise ValueError("insufficient mature fixed-arm examples")
            pred[arm] = np.nan
            continue
        values = predict_ridge(f, spec)
        if arm != BASE:
            values = values + pred[BASE].to_numpy()
        pred[arm] = np.where(eligibility(x, arm), values, np.nan)
    return models, pred


def target_scores(x, y, pred):
    """Decompose the level of the base contract and the incremental value of routing."""
    cash = y.pnl.where(y.known).unstack("arm").reindex(x.candidate_id).set_axis(x.index)
    end = pd.Timestamp(CAL_START, tz="UTC").value
    mature = y.known & y.exit_ns.lt(end)
    train_cash = y.pnl.where(mature).unstack("arm").reindex(x.candidate_id).set_axis(x.index)
    rows = []
    for arm in ARMS:
        response = cash[arm] if arm == BASE else cash[arm] - cash[BASE]
        target_train = train_cash[arm] if arm == BASE else train_cash[arm] - train_cash[BASE]
        constant = target_train[x.split.eq("train") & eligibility(x, arm)].mean()
        estimate = pred[arm] if arm == BASE else pred[arm] - pred[BASE]
        for split in ("train", "cal", "test"):
            possible = x.split.eq(split) & eligibility(x, arm)
            observed = possible & response.notna()
            valid = observed & estimate.notna()
            actual, fitted = response[valid], estimate[valid]
            if actual.nunique() > 1 and fitted.nunique() > 1:
                rho = actual.rank().corr(fitted.rank())
            else:
                rho = np.nan
            rows.append(dict(split=split, arm=arm, target="net" if arm == BASE else "advantage_over_fixed15",
                        eligible=int(possible.sum()), known_target=int(observed.sum()), scored=int(valid.sum()),
                        reference_train_mean=constant, mean=actual.mean(), q10=actual.quantile(.10),
                        median=actual.median(), q90=actual.quantile(.90),
                        fraction_zero=actual.abs().lt(1e-8).mean(), spearman=rho,
                        model_rmse=np.sqrt(((actual - fitted) ** 2).mean()),
                        constant_rmse=np.sqrt(((actual - constant) ** 2).mean())))
    return pd.DataFrame(rows)


def threshold_actions(pred, threshold):
    if pred.empty:
        return pd.Series(dtype=str, index=pred.index)
    val = pred.fillna(-np.inf).to_numpy()
    idx = np.argmax(val, axis=1)
    return pd.Series(np.where(val[np.arange(len(val)), idx] > threshold,
                              pred.columns.to_numpy()[idx], "WAIT"), index=pred.index)


def replay(x, y, actions):
    """Use predicted actions first. A lost execution outcome blocks the day."""
    entries = []
    free_at = -1
    current_day = None
    for row, arm in zip(x.itertuples(), actions, strict=True):
        if row.day != current_day:
            current_day, free_at = row.day, -1
        if arm == "WAIT" or row.signal_ns < free_at:
            continue
        v = y.loc[(row.candidate_id, arm)]
        if str(v.status).upper() in ("UNAVAILABLE", "NO_TIME"):
            raise ValueError(f"unavailable route proposed for {row.candidate_id}/{arm}")
        known = bool(v.known)
        if known and (not np.isfinite(v.pnl) or v.exit_ns < row.signal_ns):
            raise ValueError("invalid known settlement")
        free_at = int(v.exit_ns) if known else int(row.close_ns)
        entries.append((row.candidate_id, row.day, row.split, row.signal_ns, row.side, arm,
                        known, v.pnl if known else np.nan, int(v.entry_ns), int(v.exit_ns), str(v.status)))
    return pd.DataFrame(entries, columns=["candidate_id", "day", "split", "signal_ns", "side", "arm",
                                          "known", "pnl", "entry_ns", "exit_ns", "status"])


def daily_results(ledger, days):
    rows = pd.DataFrame(index=pd.Index(sorted(days), name="day"))
    grouped = ledger.groupby("day").pnl
    rows["attempts"] = grouped.size().reindex(rows.index, fill_value=0).astype(int)
    rows["unknown"] = (grouped.size() - grouped.count()).reindex(rows.index, fill_value=0).astype(int)
    rows["known_fill_sum"] = grouped.sum().reindex(rows.index, fill_value=0.).astype(float)
    rows["net"] = rows.known_fill_sum.where(rows.unknown == 0)
    return rows


def week_interval(daily):
    """Two-week circular block bootstrap of net per observed date."""
    s = daily.dropna()
    if s.empty:
        return np.nan, np.nan, 0
    index = pd.to_datetime(s.index)
    week = index - pd.to_timedelta(index.weekday, unit="D")
    g = s.groupby(week).agg(["sum", "count"]).to_numpy()
    n = len(g)
    if n < 2:
        return np.nan, np.nan, n
    offsets = np.random.default_rng(SEED).integers(n, size=(3000, (n + 1) // 2))
    ids = ((offsets[:, :, None] + np.arange(2)) % n).reshape(len(offsets), -1)[:, :n]
    totals = g[ids].sum(axis=1)
    lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
    return lo, hi, n


def best_on_common_days(series):
    # Calendar comparison never rewards a policy for an accidentally missing losing mark.
    table = pd.concat(series, axis=1).dropna()
    if table.empty:
        raise ValueError("validation has no common complete sessions")
    scores = table.mean()
    return scores.idxmax(), scores.to_dict(), len(table)


def calibrate_gate(x, y, pred, cal_days):
    cal = x.split.eq("cal")
    train_max = pred[x.split == "train"].max(axis=1).dropna()
    thresholds = dict(wait=np.inf, zero=0., train_q50=max(0., train_max.quantile(.5)),
                      train_q75=max(0., train_max.quantile(.75)))
    actions = {k: threshold_actions(pred, v) for k, v in thresholds.items()}
    daily = {k: daily_results(replay(x[cal], y, a[cal]), cal_days).net for k, a in actions.items()}
    gate, scores, n = best_on_common_days(daily)
    return thresholds, actions, gate, scores, n


def compare_feature_sets(x, y, full_pred, days, out):
    """Post-hoc feature-family diagnostic with original fit, gate and account rules."""
    geometry = ["side", "prior_attempts_log", "accept_latency_log_s", "night_width_log_usd",
                "distance_outside_edge_usd", "time_since_london_h", "time_to_clock_log_min",
                "poi_distance_to_guard", "poi_prior_days_log"]
    day_motion = ["day_progress_toward_side_atr", "london_progress_toward_side_atr"]
    cal_days = days[split_dates(days) == "cal"]
    scores, diagnostics = [], []
    for name, columns in (("geometry_clock", geometry), ("geometry_clock_day", geometry + day_motion),
                          ("full", None)):
        pred = full_pred if columns is None else fit_predict(x, y, columns)[1]
        thresholds, actions, gate, _, n = calibrate_gate(x, y, pred, cal_days)
        diagnostics.append(target_scores(x, y, pred).assign(feature_set=name))
        for split in ("train", "cal", "test"):
            subset = x.split.eq(split)
            dates = days[split_dates(days) == split]
            for label, key in (("selected", gate), ("zero", "zero")):
                ledger = replay(x[subset], y, actions[key][subset])
                daily = daily_results(ledger, dates)
                scores.append(dict(feature_set=name, split=split, policy=label, threshold_source=key,
                              threshold=thresholds[key], common_cal_days=n, days=len(dates), trades=len(ledger),
                              known=int(ledger.known.sum()), complete_days=daily.net.count(),
                              full_net=daily.net.sum(min_count=len(daily)), mean_complete_day=daily.net.mean()))
    pd.DataFrame(scores).to_csv(out / "score_ablation.csv", index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(out / "learning_ablation_targets.csv", index=False)


def matched_controls(x, y, primary, fixed, save_to):
    """Reserve at most one trade that day. All comparisons have identical capacity.

    Conditional random timing is a historical placebo. It is restricted to the
    same active day, side and chosen arm's causal availability.
    """
    first = primary.sort_values("signal_ns").groupby("day", sort=False).head(1)
    rng = np.random.default_rng(SEED)
    draws = 2000
    sums = np.zeros(draws)
    counts = np.zeros(draws, dtype=int)
    supported_draws = np.zeros(draws)
    active_known = 0
    pairs = []
    for row in first.itertuples():
        g = x[(x.day == row.day) & (x.side == row.side)]
        g = g[eligibility(g, row.arm)]
        eligible_ids = g.candidate_id.to_numpy()
        if row.candidate_id not in eligible_ids:
            raise ValueError("original signal not in matched activity set")
        pool = y.xs(row.arm, level="arm").loc[eligible_ids]
        selected = rng.integers(len(pool), size=draws)
        pay = pool.pnl.where(pool.known).to_numpy()[selected]
        sums += np.nan_to_num(pay)
        counts += np.isfinite(pay)
        if pool.known.all():
            supported_draws += pay
        active_known += int(row.known)
        control = y.loc[(row.candidate_id, BASE)]
        fixed_alt = y.loc[(row.candidate_id, fixed)]
        known_alt = bool(fixed_alt.known)
        pairs.append(dict(day=row.day, split=row.split, candidate_id=row.candidate_id, side=row.side,
                          arm=row.arm, learner_cash=row.pnl, fixed15_cash=control.pnl if control.known else np.nan,
                          validation_best_cash=fixed_alt.pnl if known_alt else np.nan,
                          validation_best_arm=fixed, pool=len(pool), pool_known=int(pool.known.sum()),
                          random_mean=pool.pnl.where(pool.known).mean()))
    pairs = pd.DataFrame(pairs, columns=["day", "split", "candidate_id", "side", "arm", "learner_cash",
                                         "fixed15_cash", "validation_best_cash", "validation_best_arm",
                                         "pool", "pool_known", "random_mean"])
    pairs.to_csv(save_to, index=False)
    complete_draws = counts == len(first)
    observed = float(first.pnl.sum()) if active_known == len(first) else None
    # A single unknown option can make the complete-only null distribution biased.
    complete_pools = bool((pairs.pool == pairs.pool_known).all())
    summary = dict(first_active_days=len(first), informative_days=int((pairs.pool > 1).sum()),
                   realized_known=active_known, full_net=observed, draws=draws,
                   complete_draws=int(complete_draws.sum()), all_pool_outcomes_known=complete_pools)
    if len(first) and observed is not None and complete_pools:
        summary.update(null_net_q025_q50_q975=np.quantile(sums, [.025, .5, .975]).tolist(),
                       fraction_random_at_least_actual=float((sums >= observed - 1e-8).mean()))
    supported = pairs[pairs.pool.eq(pairs.pool_known)].set_index("day")
    if len(supported):
        actual = supported.learner_cash.sum()
        summary["complete_pools"] = dict(days=len(supported), informative=int((supported.pool > 1).sum()),
                    actual=actual, null_q025_q50_q975=np.quantile(supported_draws, [.025, .5, .975]).tolist(),
                    fraction_random_at_least_actual=float((supported_draws >= actual - 1e-8).mean()))
    for column in ("fixed15_cash", "validation_best_cash"):
        diff = pairs.set_index("day").learner_cash - pairs.set_index("day")[column]
        lo, hi, weeks = week_interval(diff)
        summary["versus_" + column] = dict(days=int(diff.count()), weeks=weeks,
                total_difference=float(diff.sum()), mean_per_active_day=diff.mean(), low=lo, high=hi)
    return summary


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_replay(x, y, models, pred, book, daily):
    """Repeat the fit after poisoning future payoffs and reconcile the account."""
    changed = y.copy()
    cutoff_ns = pd.Timestamp(CAL_START, tz="UTC").value
    withheld = changed.exit_ns.ge(cutoff_ns) | changed.index.get_level_values("candidate_id").isin(
            x.loc[x.day.ge(CAL_START), "candidate_id"])
    changed.loc[withheld, "pnl"] = 10**8
    check_models, check_pred = fit_predict(x, changed)
    if models != check_models or not pred.equals(check_pred):
        raise ValueError("post-cutoff payouts affected frozen model or predictions")
    close_by_signal = x.set_index("candidate_id").close_ns
    for _, group in book.groupby(["policy", "day"]):
        released = group.exit_ns.where(group.known, group.candidate_id.map(close_by_signal))
        if group.signal_ns.lt(released.shift(1)).any():
            raise ValueError("overlapping positions")
    expected = (y.exit_px - y.entry_px) * y.side
    err = (expected[y.known] - y.pnl[y.known]).abs().max()
    cash = book.groupby(["split", "policy"]).pnl.sum()
    report = daily.groupby(["split", "policy"]).known_fill_sum.sum()
    diff = (cash.reindex(report.index, fill_value=0.) - report).abs().max()
    if err > 1e-8 or diff > 1e-8:
        raise ValueError("cash accounting mismatch")
    return dict(poisoned_outcomes=int(withheld.sum()), identical_models_and_predictions=True,
                one_position_at_a_time=True, max_fill_cash_error_usd=err, max_ledger_daily_error_usd=diff)


def account_diagnostics(book, daily, out):
    known = book[book.known].copy()
    known["hold_min"] = (known.exit_ns - known.entry_ns) / 60e9
    by_exit = known.groupby(["split", "policy", "status"])
    by_exit.agg(fills=("pnl", "size"), net=("pnl", "sum"), win_fraction=("pnl", lambda s: s.gt(0).mean()),
                median_hold_min=("hold_min", "median")).to_csv(out / "account_exits.csv")
    rows = []
    for (split, policy), all_days in daily.groupby(["split", "policy"]):
        pnl = all_days.set_index("day").net.dropna().sort_index()
        equity = np.r_[0., pnl.cumsum()]
        top = pnl.nlargest(5)
        rows.append(dict(split=split, policy=policy, complete=len(pnl), incomplete=len(all_days) - len(pnl),
                         best_day=pnl.max(), five_best_days=top.sum(), without_five_best=pnl.sum()-top.sum(),
                         positive_days=pnl.gt(1e-8).sum(), negative_days=pnl.lt(-1e-8).sum(),
                         flat_days=pnl.abs().lt(1e-8).sum(), drawdown_day_close_usd=(
                             (np.maximum.accumulate(equity) - equity).max() if len(all_days) == len(pnl) else np.nan)))
    pd.DataFrame(rows).to_csv(out / "score_concentration.csv", index=False)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def run(out):
    x = pd.read_parquet(out / "candidates.parquet").sort_values(["day", "signal_ns", "candidate_id"]).reset_index(drop=True)
    y = pd.read_parquet(out / "outcomes.parquet").set_index(["candidate_id", "arm"], verify_integrity=True).sort_index()
    cov = pd.read_csv(out / "coverage.csv")
    days = cov.day.drop_duplicates().sort_values()
    if x.candidate_id.duplicated().any() or not np.array_equal(split_dates(x.day), x.split):
        raise ValueError("duplicate origin or incompatible split")
    if not set(x.day).issubset(days) or y.known.isna().any():
        raise ValueError("incomplete calendar or outcome masks")
    release = y[y.day.lt(TEST_START) & y.day.ge(CAL_START) & y.known].exit_ns
    if release.ge(pd.Timestamp(TEST_START, tz="UTC").value).any():
        raise ValueError("calibration cash not yet settled at freeze")
    for arm in (*ARMS, PLACEBO):
        target = y.xs(arm, level="arm").reindex(x.candidate_id).status
        if target.isna().any() or not np.array_equal(~target.isin(["NO_TIME", "UNAVAILABLE"]), eligibility(x, arm)):
            raise ValueError(f"eligibility cannot be recovered from decision-time fields for {arm}")
    models, pred = fit_predict(x, y)
    target_scores(x, y, pred).to_csv(out / "learning_targets.csv", index=False)
    cal = x.split.eq("cal")
    cal_days = days[split_dates(days) == "cal"]
    mechanical = {arm: pd.Series(np.where(eligibility(x, arm), arm, "WAIT"), index=x.index)
                  for arm in (*ARMS, PLACEBO)}
    active_val = {arm: daily_results(replay(x[cal], y, mechanical[arm][cal]), cal_days).net for arm in ARMS}
    reference, val_arms, arm_days = best_on_common_days(active_val)
    thresholds, gated, gate, val_gates, gate_days = calibrate_gate(x, y, pred, cal_days)
    policies = {"selected": gated[gate], "learn_zero": gated["zero"], "WAIT": gated["wait"],
                "val_best_mechanical": mechanical[reference], **mechanical}
    pred_out = pd.concat([x[["candidate_id", "day", "split", "side", "signal_ns"]], pred.add_prefix("q_")], axis=1)
    pred_out["selected_action"] = gated[gate]
    pred_out["zero_action"] = gated["zero"]
    pred_out.to_parquet(out / "predictions.parquet", index=False)

    ledgers, daily_tables, summaries, intervals = [], [], [], []
    for split in ("train", "cal", "test"):
        keep = x.split.eq(split)
        date_index = days[split_dates(days) == split]
        daily_by = {}
        for policy, actions in policies.items():
            ledger = replay(x[keep], y, actions[keep])
            daily = daily_results(ledger, date_index)
            daily_by[policy] = daily.net
            ledgers.append(ledger.assign(policy=policy))
            daily_tables.append(daily.reset_index().assign(split=split, policy=policy))
            lo, hi, n_weeks = week_interval(daily.net)
            summaries.append(dict(split=split, policy=policy, sessions=len(daily), total_submitted=len(ledger),
                   active_days=int(daily.attempts.gt(0).sum()), known_settled=int(ledger.known.sum()),
                   censored=int(daily.unknown.sum()), complete_days=int(daily.net.notna().sum()),
                   full_net=daily.net.sum() if daily.net.notna().all() else np.nan,
                   complete_day_net=daily.net.sum(), mean_complete_day=daily.net.mean(),
                   positive_days=int(daily.net.gt(1e-8).sum()), weeks=n_weeks, mean_ci_low=lo, mean_ci_high=hi))
            if split == "test":
                if policy == "selected":
                    primary = ledger
                elif policy == "learn_zero":
                    ungated = ledger
        for other in ("WAIT", BASE, "val_best_mechanical", PLACEBO):
            delta = daily_by["selected"] - daily_by[other]
            lo, hi, nweeks = week_interval(delta)
            intervals.append(dict(split=split, control=other, common_complete_days=int(delta.count()), weeks=nweeks,
                                  paired_total=delta.sum(), paired_mean_day=delta.mean(), low=lo, high=hi))
    book = pd.concat([ledger for ledger in ledgers if len(ledger)], ignore_index=True)
    daily_table = pd.concat(daily_tables, ignore_index=True)
    book.to_parquet(out / "account_ledger.parquet", index=False)
    daily_table.to_csv(out / "account_daily.csv", index=False)
    account_diagnostics(book, daily_table, out)
    verification = verify_replay(x, y, models, pred, book, daily_table)
    pd.DataFrame(summaries).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(intervals).to_csv(out / "comparison_paired.csv", index=False)
    matched = matched_controls(x[x.split == "test"], y, primary, reference, out / "comparison_matched_days.csv")
    matched_zero = matched_controls(x[x.split == "test"], y, ungated, reference, out / "comparison_matched_zero.csv")
    spec = dict(fit_before=CAL_START, test_from=TEST_START, unit_oz=1., extra_commission=0.,
                ridge_alpha=ALPHA, base=BASE, arms=ARMS, paired_advantages=True, coefficient_input_clip=[-5, 5],
                thresholds=thresholds, selected_gate=gate, selected_threshold=thresholds[gate],
                validation_gate_net_per_common_day=val_gates, validation_gate_common_days=gate_days,
                best_validation_arm=reference, validation_arm_net_per_common_day=val_arms,
                validation_arm_common_days=arm_days, model=models, matched_activity=matched, matched_zero=matched_zero,
                checks=verification, source_sha256={name: digest(out / name) for name in
                             ("candidates.parquet", "outcomes.parquet", "coverage.csv")})
    (out / "model.json").write_text(json.dumps(clean(spec), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    compare_feature_sets(x, y, pred, days, out)
    print(pd.DataFrame(summaries).query("split=='test'")[["policy","total_submitted","censored","full_net","complete_day_net","mean_complete_day"]].to_string(index=False))
    print("calibration:", gate, reference, "| matched:", matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().root)
