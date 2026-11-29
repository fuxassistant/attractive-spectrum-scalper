"""One-position replay of the published mechanical proposals with one optional close."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit

BASE = Path(__file__).resolve().parents[2] / "research_results" / "poi_contact_decision"
DEST = BASE / "accounts"
N_RANDOM = 400
N_BOOT = 3000
TIMEOUT_PLUS_LATENCY = 900_100_000_000


@njit(cache=True)
def occupy(signal, end):
    """Rows sorted by signal and pre-existing tie priority. Entry order locks the account."""
    pick = np.zeros(len(signal), np.bool_)
    free = -1
    for i in range(len(signal)):
        if signal[i] >= free:
            pick[i] = True
            free = end[i]
    return pick


def queue_reference(signal, end):
    picks = []
    i = 0
    while i < len(signal):
        picks.append(i)
        i = signal.searchsorted(end[i], side="left")
    return np.array(picks, dtype=int)


def drawdown(cash):
    equity = np.r_[0., np.cumsum(cash)]
    return float((np.maximum.accumulate(equity) - equity).max())


def contributions(old, old_cash, new, new_cash):
    common = old & new
    old_known = np.isfinite(old_cash)
    new_known = np.isfinite(new_cash)
    paired = common & old_known & new_known
    one_known = common & (old_known ^ new_known)
    shared = (new_cash[paired] - old_cash[paired]).sum()
    one = new_cash[one_known & new_known].sum() - old_cash[one_known & old_known].sum()
    added = new_cash[new & ~old & new_known].sum()
    removed = old_cash[old & ~new & old_known].sum()
    total = new_cash[new & new_known].sum() - old_cash[old & old_known].sum()
    assert np.isclose(total, shared + one + added - removed)
    return dict(shared=int(common.sum()), paired=int(paired.sum()), shared_delta=shared,
                one_sided_known=int(one_known.sum()), one_sided_known_delta=one,
                added=int((new & ~old).sum()), removed=int((old & ~new).sum()),
                added_unknown=int((new & ~old & ~new_known).sum()),
                removed_unknown=int((old & ~new & ~old_known).sum()),
                added_cash=added, removed_cash=removed, known_sum_delta=total)


class Replay:
    def __init__(self, frame, shadow=False):
        self.d = frame
        self.shadow = shadow
        self.signal = frame.signal_ns.to_numpy()
        self.eligible = frame.eligible.to_numpy(dtype=bool)
        self.dates, self.date_labels = pd.factorize(frame.date, sort=True)
        self.n_dates = len(self.date_labels)
        self.hold_cash = frame.hold_cash.to_numpy()
        self.close_cash = frame.close_cash.to_numpy()
        reservation = frame.entry_ns.to_numpy() + TIMEOUT_PLUS_LATENCY
        self.hold_end = np.where(frame.hold_exit_ns >= 0, frame.hold_exit_ns, reservation)
        self.close_end = np.where(frame.close_exit_ns >= 0, frame.close_exit_ns, reservation)
        assert (self.hold_end > self.signal).all()
        assert (self.close_end[self.eligible] > self.signal[self.eligible]).all()
        np.testing.assert_array_equal(np.isfinite(self.hold_cash), frame.hold_exit_ns.ge(0))
        np.testing.assert_array_equal(np.isfinite(self.close_cash), frame.close_exit_ns.ge(0))
        assert (frame.decision_ns[self.eligible] > frame.entry_ns[self.eligible]).all()
        assert not frame.origin_id.duplicated().any()
        assert frame.signal_ns.is_monotonic_increasing

    def simulate(self, close, check=False):
        assert not (close & ~self.eligible).any()
        # Shadow lock keeps the original stop/take/timer clock running after the cash trade closes.
        end = self.hold_end if self.shadow else np.where(close, self.close_end, self.hold_end)
        picked = occupy(self.signal, end)
        cash = np.where(close, self.close_cash, self.hold_cash)
        known = picked & np.isfinite(cash)
        unknown = picked & ~known
        if check:
            np.testing.assert_array_equal(np.flatnonzero(picked), queue_reference(self.signal, end))
        sums = np.bincount(self.dates[known], weights=cash[known], minlength=self.n_dates)
        missing = np.bincount(self.dates[unknown], minlength=self.n_dates)
        return picked, cash, sums, missing

    def record(self, policy, close, part, result):
        picked, cash, sums, missing = result
        known = picked & np.isfinite(cash)
        complete = missing == 0
        led = self.d.loc[picked, ["origin_id", "date", "fold_id", "signal_ns", "entry_ns", "side",
                                  "priority", "eligible", "decision_ns"]].copy()
        led["policy"] = policy
        led["close_requested"] = close[picked]
        led["cash"] = cash[picked]
        led["exit_ns"] = np.where(close[picked], self.d.close_exit_ns[picked], self.d.hold_exit_ns[picked])
        led["reserved_until_ns"] = self.hold_end[picked] if self.shadow else np.where(
            close[picked], self.close_end[picked], self.hold_end[picked])
        per_day = led.groupby("date").cash
        dd = [drawdown(vals.to_numpy()) for _, vals in per_day if vals.notna().all()]
        row = dict(policy=policy, offers=len(self.d), requests=int(close.sum()), admitted=int(picked.sum()),
                   eligible_admitted=int((self.eligible & picked).sum()), closes=int((close & picked).sum()),
                   known=int(known.sum()), unknown=int(missing.sum()), observed_cash=sums.sum(),
                   complete_days=int(complete.sum()), complete_cash=sums[complete].sum(),
                   worst_intraday_realized_dd_on_complete_days=max(dd) if dd else None,
                   positive_complete_days=int((complete & (sums > 1e-8)).sum()), period=part)
        return row, led


def interval(delta, clean, folds, forward):
    rng = np.random.default_rng(27011)
    if not clean.any():
        return np.nan, np.nan
    if forward:
        available = delta[clean]
        if len(available) < 2:
            return np.nan, np.nan
        draws = rng.choice(available, size=(N_BOOT, len(available)), replace=True).sum(axis=1)
    else:
        by_week = np.bincount(folds[clean], weights=delta[clean], minlength=44)
        starts = rng.integers(0, 44, (N_BOOT, 11))
        blocks = (starts[:, :, None] + np.arange(4)) % 44
        draws = by_week[blocks].sum(axis=(1, 2))
    return tuple(np.quantile(draws, [.025, .975]))


def evaluate(part, shadow=False, source=BASE):
    forward = part == "forward"
    d = pd.read_parquet(source / ("forward.parquet" if forward else "origins.parquet"))
    if not forward:
        d = d[d.fold_id >= 0]
    scores = pd.read_parquet(source / ("forward_predictions.parquet" if forward else "predictions.parquet"))
    names = [col for col in scores if col.startswith("score_")]
    assert len(d) == len(scores) == (787 if forward else 44200)
    pred = scores.set_index("origin_id", verify_integrity=True).loc[d.origin_id]
    np.testing.assert_array_equal(pred.decision_ns.fillna(-1), d.decision_ns.fillna(-1))
    for col in names:
        d[col] = pred[col].to_numpy()
    d = d.sort_values(["signal_ns", "priority", "origin_id"]).reset_index(drop=True)
    replay = Replay(d, shadow=shadow)
    eligible = replay.eligible
    actions = {"hold": np.zeros(len(d), dtype=bool), "close_all": eligible.copy()}
    if "reaction_sign" in d.columns:
        actions["close_after_reject"] = eligible & d.reaction_sign.eq(-1).to_numpy()
        actions["close_after_pass"] = eligible & d.reaction_sign.eq(1).to_numpy()
        np.testing.assert_array_equal(actions["close_after_reject"] | actions["close_after_pass"], eligible)
    for col in names:
        assert d.loc[~eligible, col].isna().all()
        actions[col[6:]] = d[col].to_numpy() > 0.
    assert "full" in actions
    policies, ledgers, daily, decomps = [], [], [], []
    results = {}
    folds = d.groupby("date", sort=True).fold_id.first().to_numpy()
    folds_per_date = d.groupby("date").fold_id.nunique()
    assert (folds_per_date == 1).all()
    destination = source / "accounts"
    output = (destination / "shadow" if shadow else destination) / part
    output.mkdir(parents=True, exist_ok=True)

    for name, close in actions.items():
        res = replay.simulate(close, check=True)
        results[name] = res
        picked, cash, sums, missing = res
        row, ledger = replay.record(name, close, part, res)
        policies.append(row)
        ledgers.append(ledger)
        daily.append(pd.DataFrame(dict(date=replay.date_labels, fold_id=folds, policy=name,
                                       observed_cash=sums, unknown=missing)))
        holdpick, holdcash, _, _ = results["hold"]
        if shadow:
            np.testing.assert_array_equal(holdpick, picked)
        paired_contact = holdpick & close & np.isfinite(cash) & np.isfinite(holdcash)
        drow = contributions(holdpick, holdcash, picked, cash)
        drow.update(policy=name, fixed_hold_ledger_closes=int((holdpick & close).sum()),
                    fixed_hold_ledger_paired=int(paired_contact.sum()),
                    fixed_hold_ledger_paired_delta=(cash[paired_contact] - holdcash[paired_contact]).sum())
        decomps.append(drow)

    archive = BASE.parent / "renko_passage_atlas" / "models"
    previous = pd.read_csv((archive / "forward" if forward else archive) / "accounts.csv")
    control = previous.set_index("policy").loc["mechanic"]
    hold = policies[0]
    for key in ["admitted", "known", "unknown"]:
        assert hold[key] == control[key], f"baseline differs: {key}"
    np.testing.assert_allclose(hold["observed_cash"], control.cash, atol=1e-7)
    if not forward:
        prior = pd.read_parquet(archive / "ledger.parquet", filters=[("policy", "==", "mechanic")])
        for key in ["origin_id", "signal_ns", "exit_ns"]:
            np.testing.assert_array_equal(ledgers[0][key].to_numpy(), prior[key].to_numpy())
        np.testing.assert_allclose(ledgers[0].cash, prior.cash, equal_nan=True, atol=1e-7)

    # The shuffled flags preserve exact requested actions among comparable decision opportunities.
    period_key = "date" if forward else "fold_id"
    strat = [period_key, "side", "scale", "family", "session_bucket"]
    if shadow:
        d["original_slot_occupied"] = results["hold"][0]
        strat.append("original_slot_occupied")
    groups = list(d.loc[eligible].groupby(strat, dropna=False).groups.values())
    groups = [np.asarray(ids, dtype=int) for ids in groups]
    primary = actions["full"]
    mixed = [ids for ids in groups if primary[ids].any() and not primary[ids].all()]
    rng = np.random.default_rng(27112 if forward else 27111)
    random_cash, random_miss, random_summaries = [], [], []
    for run in range(N_RANDOM):
        close = primary.copy()
        for ids in mixed:
            close[ids] = rng.permutation(primary[ids])
        assert close.sum() == primary.sum()
        picked, cash, sums, missing = replay.simulate(close, check=(run == 0))
        if shadow:
            assert (picked & close).sum() == (picked & primary).sum()
        random_cash.append(sums)
        random_miss.append(missing)
        random_summaries.append(dict(run=run, admitted=int(picked.sum()),
                                     eligible_admitted=int((picked & eligible).sum()), closes=int((close & picked).sum()),
                                     unknown=int(missing.sum()), observed_cash=sums.sum()))
    rs, rm = np.array(random_cash), np.array(random_miss)
    random_mean = rs.mean(axis=0)
    all_clean = (rm.sum(axis=0) == 0) & (results["hold"][3] == 0) & (results["full"][3] == 0)
    comparisons = []
    for name, (_, _, sums, missing) in results.items():
        for other in ["hold", "full", "random"]:
            if other == name:
                continue
            if other == "random":
                opponent, other_ok = random_mean, rm.sum(axis=0) == 0
            else:
                opponent, other_ok = results[other][2], results[other][3] == 0
            delta = sums - opponent
            samples = dict(observed_sums=np.ones(len(folds), dtype=bool),
                           pair_complete=(missing == 0) & other_ok,
                           shared_complete=all_clean & (missing == 0) & other_ok)
            for scope, mask in samples.items():
                low, high = interval(delta, mask, folds, forward)
                permutation_p = np.nan
                if other == "random" and mask.any():
                    permutation_p = (1 + (rs[:, mask].sum(axis=1) >= sums[mask].sum() - 1e-7).sum()) / (N_RANDOM + 1)
                comparisons.append(dict(policy=name, comparator=other, sample=scope, days=int(mask.sum()),
                                        cash=sums[mask].sum(), comparator_cash=opponent[mask].sum(),
                                        delta=delta[mask].sum(), low=low, high=high, permutation_p=permutation_p))
    pd.concat(ledgers, ignore_index=True).to_parquet(output / "ledgers.parquet", index=False)
    pd.concat(daily, ignore_index=True).to_csv(output / "daily.csv", index=False)
    pd.DataFrame(policies).to_csv(output / "policies.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "comparisons.csv", index=False)
    pd.DataFrame(decomps).to_csv(output / "queue_effects.csv", index=False)
    pd.DataFrame(random_summaries).to_csv(output / "random.csv", index=False)
    np.savez_compressed(output / "random_daily.npz", dates=replay.date_labels.astype(str).to_numpy(dtype=str),
                        cash=rs, unknown=rm)
    (output / "receipt.json").write_text(json.dumps(dict(rows=len(d), eligible=int(eligible.sum()),
        days=len(folds), groups=len(groups), mixed_groups=len(mixed), fixed_clean_days=int(all_clean.sum()),
        hold_equals_previous_mechanical_ledger=True, null_draws=N_RANDOM, seed=27112 if forward else 27111, boot_draws=N_BOOT,
        shadow=shadow, full_unknown_reservation="entry+900.1s", null_assignment="matched flags among all eligible proposals"),
        indent=2), encoding="utf8")
    print(part, pd.DataFrame(policies)[["policy", "admitted", "closes", "unknown", "observed_cash"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["history", "forward", "both"], default="both")
    parser.add_argument("--shadow", action="store_true", help="retain a shadow mechanical trade after an early close")
    parser.add_argument("--source", type=Path, default=BASE, help="source of decisions and forecasts")
    args = parser.parse_args()
    request = args.part
    for period in (["history", "forward"] if request == "both" else [request]):
        evaluate(period, args.shadow, args.source)
