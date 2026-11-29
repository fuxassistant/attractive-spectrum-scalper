"""Audit a randomized one-position policy with exact expectations and actual sampled account paths."""
import json

import numpy as np
import pandas as pd
import torch

from .dataset import OUT
from .direct_week import Market, expected_account, source
from .evaluate import select_account, weekly_view
from .mirror_eval import add_choice, trade_row
from .robust_summary import adjacent_bootstrap


ACTIONS = np.array([0, 1, -1])
PROBS = ["wait", "toward", "away"]
MC_SEED = 120426
DRAWS = 512


def forward_mass(prob, active, rewards, release):
    """Propagate free-account mass forward independently of the backward training algorithm."""
    ndays, width = active.shape
    day = np.arange(ndays)
    mass = np.zeros((ndays, width + 1))
    mass[:, 0] = 1.
    cash = np.zeros(ndays)
    count = np.zeros(ndays)
    for k in range(width):
        state = mass[:, k]
        live = state * active[:, k]
        mass[:, k + 1] += state * (~active[:, k]) + live * prob[:, k, 0]
        for j in range(2):
            order = live * prob[:, k, j + 1]
            cash += order * rewards[:, k, j]
            count += order
            mass[day, release[:, k, j]] += order
    np.testing.assert_allclose(mass[:, -1], 1., atol=1e-6)
    return np.column_stack([cash, count])


def sampled(p, market, u):
    """Event-order sampling, including path-dependent blocked signals and unknown trades."""
    days, width = market.active.shape
    n = len(u)
    account = np.zeros((n, days))
    count = np.zeros_like(account)
    slot = np.zeros((n, days), np.int64)
    complete = np.ones((n, days), bool)
    cols = np.arange(days)
    rows, active = market.rows.numpy(), market.active.numpy()
    rewards, release = market.cash.numpy(), market.next.numpy()
    for k in range(width):
        available = (slot <= k) & active[:, k]
        idx = rows[:, k]
        noise = u[:, idx]
        p_wait, p_toward = p[idx, 0], p[idx, 1]
        toward = available & (noise >= p_wait) & (noise < p_wait + p_toward)
        away = available & (noise >= p_wait + p_toward)
        for j, opening in enumerate([toward, away]):
            y = rewards[:, k, j]
            count += opening
            account += opening * y
            complete &= ~(opening & ~market.arm_known[:, k, j])
            slot = np.where(opening, release[cols, k, j], slot)
    account[~complete] = np.nan
    return account, count


def calc_policy(meta, p, f, market, draws, audit):
    probs = p[market.rows.numpy()]
    pr = torch.from_numpy(probs)
    values = expected_account(pr, market.active, market.cash.double(), market.next).numpy()
    mass = forward_mass(probs, market.active.numpy(), market.cash.numpy(), market.next.numpy())
    np.testing.assert_allclose(values, mass, atol=1e-8)
    ledger = market.cal.copy().set_index("day")
    ledger["cash"] = np.where(ledger.fully_known, values[:, 0], np.nan)
    ledger["orders"] = np.where(ledger.fully_known, values[:, 1], np.nan)
    choice = ACTIONS[np.argmax(p, axis=1)]
    action_rows = add_choice(f, choice, 4)
    _, deterministic = select_account(action_rows, market.cal.day, "X")
    fn = ledger.fully_known.to_numpy()
    greedy_prob = np.eye(3)[np.argmax(p, axis=1)][market.rows]
    greedy_exact = expected_account(torch.from_numpy(greedy_prob), market.active,
                                    market.cash.double(), market.next).numpy()
    np.testing.assert_allclose(greedy_exact[fn], deterministic[["cash","orders"]].to_numpy(dtype=float)[fn], atol=2e-5)
    summaries, greedy, stochastic, week_rows, day_rows = [], [], [], [], []
    monte = sampled(p, market, draws) if draws is not None else None
    for split, groups in ledger[~ledger.split.eq("train")].groupby("split"):
        key = dict(**meta, split=split)
        d = groups[["cash", "orders"]].copy()
        w = weekly_view(d)
        strict = w[w.full_calendar].cash.dropna()
        complete = groups.fully_known
        n = int(complete.sum())
        summaries.append(dict(**key, days=len(d), complete_days=n, complete_weeks=len(strict),
                              cash_known=d.cash.sum(), expected_orders=d.orders.sum(),
                              expected_orders_per_complete_day=d.orders.sum()/n,
                              complete_days_mean_at_least_two=int(d.orders.ge(2).sum()),
                              positive_day=int(d.cash.gt(1e-8).sum()),
                              positive_weeks=int(strict.gt(1e-8).sum()), median_week=strict.median(),
                              worst_week=strict.min(), worst_half_mean=strict.nsmallest((len(strict)+1)//2).mean()))
        day_rows.append(d.reset_index().assign(**key))
        week_rows.append(w.rename_axis("week").reset_index().assign(**key, account="expected"))
        sub = f[f.split.eq(split)]
        a, wg = trade_row(sub, choice[sub.index], 4, d.index)
        greedy.append(dict(**key, **a, common_known_sum=deterministic.cash.reindex(d.index)[complete].sum()))
        week_rows.append(wg.rename_axis("week").reset_index().assign(**key, account="greedy"))
        if monte is None:
            continue
        idx = market.days.get_indexer(d.index[complete])
        cash, orders = monte[0][:,idx], monte[1][:,idx]
        if np.isnan(cash).any():
            raise ValueError("Unexpected incomplete sampled account on both-arm complete date")
        total = cash.sum(1)
        norders = orders.sum(1)
        se = total.std(ddof=1) / np.sqrt(len(total))
        error = abs(total.mean() - d.cash.sum())
        if error > 5 * se + 1e-5:
            raise AssertionError(f"Sampled vs exact cash disagreement {meta} {split}")
        count_se = norders.std(ddof=1) / np.sqrt(len(total))
        if abs(norders.mean() - d.orders.sum()) > 5*count_se+1e-5:
            raise AssertionError("Sampled vs exact count disagreement")
        wc = np.stack([cash[:, (pd.to_datetime(d.index[complete]).to_period("W-SUN") == week)].sum(1)
                       for week in strict.index], axis=1)
        med = np.median(wc, axis=1)
        all_idx = market.days.get_indexer(d.index)
        all_complete = np.isfinite(monte[0][:, all_idx]).all(1)
        row = dict(**key, draws=len(total), exact_cash=d.cash.sum(), mc_mean=total.mean(),
                   mc_standard_error=se, actual_total_positive=np.mean(total>1e-8),
                   full_calendar_realizations=int(all_complete.sum()),
                   complete_days=n,complete_weeks=len(strict))
        for name, values_mc in [("cash", total), ("week_median", med), ("orders_per_day", norders/n),
                                ("days_at_least_two", (orders>=2).sum(1))]:
            for q in [.05,.50,.95]:
                row[f"{name}_p{int(q*100):02}"] = np.quantile(values_mc, q)
        stochastic.append(row)
        audit.append(dict(**key, mc_error=error, mc_cash_se=se,
                          greedy_common_dates=int(complete.sum())))
    return summaries,greedy,stochastic,week_rows,day_rows


def paired(weekly):
    contrasts = []
    z = weekly[weekly.full_calendar & weekly.representation.ne("control") & weekly.seed.eq("ensemble")]
    for (rep,sched,split,account), g in z.groupby(["representation","schedule","split","account"]):
        for suffix in ["free","at_least_two"]:
            c = g.pivot(index="week", columns="goal", values="cash")
            pair = c[["lower_half_"+suffix,"mean_week_"+suffix]].dropna().sort_index()
            dt = pd.to_datetime(pair.index.astype(str).str[:10])
            contrasts.append(dict(representation=rep,schedule=sched,split=split,account=account,
                                  activity=suffix,**adjacent_bootstrap(pair.to_numpy(),dt)))
    return pd.DataFrame(contrasts)


def run():
    torch.set_num_threads(1)
    f, cal = source()
    market = Market(f, cal)
    # Preserve source precision in the audit. Training uses float32 on the same one-decimal cash.
    raw = f[["pnl4", "away_pnl4"]].to_numpy()[market.rows]
    market.arm_known = np.isfinite(raw)
    market.cash = torch.from_numpy(np.nan_to_num(raw, nan=0.))
    draws = np.random.default_rng(MC_SEED).random((DRAWS, len(f)))
    store = [[], [], [], [], []]
    audit = []
    def account(key, probabilities, sampled_draws):
        probabilities = np.asarray(probabilities, dtype="float64")
        probabilities /= probabilities.sum(axis=1)[:, None]
        for target, records in zip(store, calc_policy(key, probabilities, f, market, sampled_draws, audit)):
            target.extend(records)
    for name, shares in dict(wait=[1.,0.,0.], always_toward=[0.,1.,0.],
                             always_away=[0.,0.,1.], fair=[.50,.25,.25]).items():
        account(dict(representation="control",goal=name,seed="control",schedule="fixed"),
                np.tile(shares,(len(f),1)),draws)
    for rep in ["geometry","latent"]:
        pred = pd.read_parquet(OUT/f"direct_{rep}_predictions.parquet")
        for (goal, seed, sched), g in pred.groupby(["goal","seed","schedule"]):
            loc = pd.Index(f.id).get_indexer(g.id)
            if (loc < 0).any() or len(g) != f.split.ne("train").sum() or len(set(loc)) != len(g):
                raise ValueError("Incorrect prediction coverage")
            p = np.zeros((len(f),3));p[:,0]=1.
            p[loc] = g[PROBS]
            account(dict(representation=rep,goal=goal,seed=str(seed),schedule=sched), p,
                    draws if str(seed)=="ensemble" else None)
    for name, records in zip(["expected","greedy","stochastic","weekly","daily"],store):
        df = pd.concat(records,ignore_index=True) if name in ["weekly","daily"] else pd.DataFrame(records)
        df.to_csv(OUT/f"direct_{name}.csv",index=False)
        if name=="weekly":
            paired(df).to_csv(OUT/"direct_paired.csv",index=False)
    receipt=dict(date_count=len(cal),signals=len(f),policies=int(len(store[0])/3),random_seed=MC_SEED,
                 draws=DRAWS, ensemble_and_control_split_checks=len(audit),
                 max_mc_error_in_standard_errors=max((r["mc_error"]/r["mc_cash_se"] if r["mc_cash_se"]>1e-8 else 0.) for r in audit),
                 forward_occupancy_vs_backward_accounts="every_policy_every_day",
                 deterministic_replay_vs_dirac_backward_account="all_common_complete_days")
    (OUT/"direct_account_verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__ == "__main__":
    run()
