"""Replay a single capital slot for frozen post-stop choices, preserving execution uncertainty."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_persistence.evaluate import (
    LATERAL, OUT as ARCHIVE, PREVIOUS, account, choose_at_signal, closed_drawdown, permutation,
)


OUT = Path("research_results/poi_stop_evidence")
STRICT = ("post", "combined", "previous", "archive", "snapshot", "wait", "one_shot")
CONTROLS = ("wait", "one_shot", "archive", "previous", "cash")


def align_choices(states, scores):
    public = states.signal.isin(LATERAL).to_numpy()
    keys = ["episode_id", "decision_ns"]
    expected = pd.MultiIndex.from_frame(states.loc[public, keys])
    decisions = scores.set_index(keys).choice
    if not decisions.index.is_unique or not expected.is_unique or set(expected) != set(decisions.index):
        raise ValueError("Missing, duplicate or mismatched public decision clocks")
    if not decisions.isin([-1, 0, 1]).all():
        raise ValueError("Unsupported action")
    actions = np.zeros(len(states), dtype=np.int8)
    actions[public] = decisions.reindex(expected).to_numpy()
    return actions


def shared_days(ledgers):
    return set.intersection(*(set(g.loc[g.complete, "date"]) for g in ledgers))


def ceiling(repeat, reverse):
    known = repeat.notna() & reverse.notna()
    best = np.maximum(repeat[known], reverse[known]).clip(lower=0.)
    return known, best


def paired(a, b, clean):
    if not a.episode_id.equals(b.episode_id):
        raise ValueError("Account schedules differ")
    usable = a.date.isin(clean)
    left, right = a[usable], b[usable]
    delta = left.cash - right.cash
    daily = delta.groupby(left.date).sum().to_numpy()
    if len(daily):
        rng = np.random.default_rng(2711)
        boots = rng.choice(daily, (3000, len(daily))).mean(axis=1)
        lo, hi = np.quantile(boots, [.025, .975])
    else:
        lo = hi = np.nan
    return dict(days=len(daily), onsets=int(usable.sum()), net=left.cash.sum(), base=right.cash.sum(),
                delta=delta.sum(), mean_day=daily.mean() if len(daily) else np.nan, lo_day=lo, hi_day=hi,
                days_up=int((daily>1e-8).sum()), days_down=int((daily < -1e-8).sum()),
                executed_repeats=int(left.took_repeat.sum()), executed_flips=int(left.took_flip.sum()),
                units=int(left.took_repeat.sum()+left.took_flip.sum()),
                drawdown=closed_drawdown(left.cash.to_numpy()) if len(left) else np.nan)


def inputs():
    filters = [("latency_ms", "==", 100), ("rule", "in", ["one_shot", "signal_same_1", "signal_flip_1"])]
    paths = pd.read_parquet(ARCHIVE / "paths.parquet", filters=filters)
    first = paths[paths.rule.eq("one_shot")]
    old = pd.read_parquet(PREVIOUS / "ledger.parquet", columns=["episode_id", "ssl"],
                          filters=[("latency_ms", "==", 100), ("rule", "==", "ssl")]).set_index("episode_id").ssl
    threshold = first.loc[first.eligible & first.split.eq("cal"), "episode_id"].map(old).quantile(2/3)
    test = paths[paths.split.eq("test")].sort_values(["date", "visit_ns", "episode_id"])
    arms = {name: g.reset_index(drop=True) for name, g in test.groupby("rule")}
    base = arms["one_shot"]
    assert all(base.episode_id.equals(g.episode_id) for g in arms.values())
    gates = {"all": base.eligible.to_numpy(),
             "previous_ssl": (base.eligible & base.episode_id.map(old).ge(threshold)).to_numpy()}
    return arms, gates


def track(frame, gate):
    stats, ledger = account(frame, gate)
    executed = ledger.status.eq(1) & frame.entry_ns.ge(0) & frame.qty.gt(0)
    ledger["took_repeat"] = executed & frame.action.eq("retry")
    ledger["took_flip"] = executed & frame.action.eq("flip")
    return stats, ledger


def check_archive(ledgers, cohort):
    aliases = {"wait": "signal_flat", "cash": "WAIT", "one_shot": "one_shot", "archive": "learned_1",
               "fixed_repeat": "signal_same_1", "fixed_flip": "signal_flip_1"}
    old = pd.read_parquet(ARCHIVE / "account_ledger.parquet",
                          filters=[("latency_ms","==",100), ("split","==","test"), ("cohort","==",cohort)])
    for name, control in aliases.items():
        historical = old[old.rule.eq(control)].set_index("episode_id").sort_index()
        new = ledgers[name].set_index("episode_id").sort_index()
        pd.testing.assert_index_equal(historical.index, new.index)
        for col in ("status", "cash", "complete"):
            np.testing.assert_allclose(new[col], historical[col], atol=1e-10, rtol=0, equal_nan=True)


def main():
    arms, gates = inputs()
    same, reverse, base = (arms[k] for k in ("signal_same_1", "signal_flip_1", "one_shot"))
    choices = pd.read_parquet(OUT / "choices.parquet", filters=[("fold", "==", "test")])
    picks = {name: align_choices(same, g) for name, g in choices.groupby("policy")}
    frames = {name: choose_at_signal(same, reverse, base, choice, name) for name, choice in picks.items()}
    frames.update(one_shot=base, cash=base)
    periods = {"late": np.ones(len(base), bool),
               "atlas8": base.date.between("2026-07-06", "2026-08-30").to_numpy()}
    summary, pairs, nulls, potential, daily_ledgers = [], [], [], [], []
    for cohort, gate in gates.items():
        ledger = {}
        for name, frame in frames.items():
            selected = gate if name != "cash" else np.zeros_like(gate)
            stats, book = track(frame, selected)
            ledger[name] = book
            summary.append(dict(period="late", cohort=cohort, policy=name, **stats))
            sub = periods["atlas8"]
            substats, _ = track(frame[sub].reset_index(drop=True), selected[sub])
            summary.append(dict(period="atlas8", cohort=cohort, policy=name, **substats))
            daily_ledgers.append(book.assign(cohort=cohort, policy=name))
        check_archive(ledger, cohort)
        for period, window in periods.items():
            books = {k: b.loc[window] for k, b in ledger.items()}
            uniform = shared_days([books[k] for k in STRICT])
            for name, g in books.items():
                for control in CONTROLS:
                    if name == control:
                        continue
                    target = books[control]
                    clean_pair = shared_days([g, target])
                    pairs.append(dict(period=period, cohort=cohort, policy=name, control=control,
                                      support="pair", **paired(g, target, clean_pair)))
                    if name in STRICT and control in STRICT:
                        pairs.append(dict(period=period, cohort=cohort, policy=name, control=control,
                                          support="same_days", **paired(g, target, uniform)))
            eligible = window & gate & same.signal.isin(LATERAL).to_numpy()
            for state in ["all", *LATERAL]:
                take = eligible if state=="all" else eligible & same.signal.eq(state).to_numpy()
                a, b = same.loc[take, "incremental_pnl"], reverse.loc[take, "incremental_pnl"]
                known, best = ceiling(a, b)
                potential.append(dict(period=period, cohort=cohort, state=state, public=len(a),
                    both_known=int(known.sum()), some_positive=int(best.gt(1e-8).sum()),
                    both_positive=int(((a[known]>1e-8)&(b[known]>1e-8)).sum()),
                    best_cash=best.sum(), repeat=a[known].sum(), reverse=b[known].sum(),
                    wait=0., unit="USD/oz per single contract"))
            for name in ("combined", "combined_zero", "combined_probe", "archive", "snapshot", "snapshot_probe"):
                if name in picks and cohort=="all":
                    nulls.append(dict(period=period, cohort=cohort, policy=name,
                                      **permutation(arms, picks[name], gate, window)))
    pd.concat(daily_ledgers).to_parquet(OUT / "account_ledger.parquet", index=False)
    pd.DataFrame(summary).to_csv(OUT / "accounts.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "account_pairs.csv", index=False)
    pd.DataFrame(nulls).to_csv(OUT / "matched_shuffle.csv", index=False)
    pd.DataFrame(potential).to_csv(OUT / "potential.csv", index=False)


if __name__ == "__main__":
    main()
