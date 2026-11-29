"""Full single-position account and frequency-matched controls for the frozen stall policy."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


ROOT = Path("research_results/poi_stall_transfer")
SEED = 20261126
STATUS = np.array(["known", "unknown", "displaced", "frozen"])


@njit
def _replay(day, decision, eligible, flags, hold_cash, hold_exit, close_cash, close_exit):
    n = len(decision)
    status = np.empty(n, np.int8)
    cash = np.zeros(n)
    reached = np.zeros(n, np.bool_)
    close = np.zeros(n, np.bool_)
    exit_ns = np.full(n, -1, np.int64)
    current_day = -1
    free = -1
    frozen = False
    for i in range(n):
        if day[i] != current_day:
            current_day = day[i]
            free, frozen = -1, False
        if frozen:
            status[i] = 3
        elif decision[i] <= free:
            status[i] = 2
        else:
            reached[i] = eligible[i]
            close[i] = reached[i] and flags[i]
            amount = close_cash[i] if close[i] else hold_cash[i]
            finished = close_exit[i] if close[i] else hold_exit[i]
            if finished < decision[i] or not np.isfinite(amount):
                status[i], cash[i], frozen = 1, np.nan, True
            else:
                status[i], cash[i], free, exit_ns[i] = 0, amount, finished, finished
    return status, cash, reached, close, exit_ns


def closed_drawdown(cash):
    equity = np.r_[0., np.cumsum(cash[np.isfinite(cash)])]
    return float((np.maximum.accumulate(equity) - equity).max())


class Bank:
    def __init__(self, frame, dates):
        self.frame = frame.sort_values(["date", "decision_ns"], kind="stable").reset_index(drop=True)
        self.dates = list(dates)
        if self.dates != sorted(set(self.dates)):
            raise ValueError("date manifest must be sorted without duplicates")
        f = self.frame
        if f.duplicated(["date", "decision_ns"]).any() or not set(f.date).issubset(self.dates):
            raise ValueError("unregistered date or conflicting parent slot")
        for col in ["eligible", "model_close"]:
            if f[col].isna().any() or not f[col].isin([True,False]).all():
                raise ValueError("missing or invalid " + col)
        yes = f.eligible.astype(bool)
        if f.loc[yes, ["visit_ns","lag_min","spread_r","side"]].isna().any().any():
            raise ValueError("missing inference-time matching covariate")
        if (f.model_close & ~yes).any() or (f.loc[yes, "visit_ns"] < f.loc[yes, "decision_ns"]).any():
            raise ValueError("action lacks a live post-entry visit")
        for act in ["hold", "close"]:
            end = f[act+"_exit_ns"].fillna(-1)
            start = f.decision_ns if act == "hold" else f.visit_ns
            check = end.gt(0) if act == "hold" else end.gt(0) & yes
            if (end[check] < start[check]).any():
                raise ValueError("exit before decision")
        self.day = pd.Categorical(f.date, categories=self.dates).codes.astype(np.int32)
        self.clock = f.decision_ns.to_numpy(dtype="int64")
        self.eligible = yes.to_numpy(dtype=bool)
        self.strata = ((f.side.eq(1).astype(int)*4 + f.lag_min.le(5).astype(int)*2
                        + f.spread_r.ge(.25).astype(int)).to_numpy(dtype=int))
        self.arms = tuple(f[col].fillna(-1).to_numpy(dtype="int64") if col.endswith("_ns")
                          else f[col].to_numpy(dtype=float, na_value=np.nan)
                          for col in ["hold_cash","hold_exit_ns","close_cash","close_exit_ns"])

    def arrays(self, flags):
        flags = np.asarray(flags, dtype=bool)
        if len(flags) != len(self.clock):
            raise ValueError("policy flags do not match the parent schedule")
        return _replay(self.day, self.clock, self.eligible, flags, *self.arms)

    def daily(self, run):
        status, cash, reached, close, _ = run
        count = lambda weights: np.bincount(self.day, weights=weights, minlength=len(self.dates))
        return count(np.nan_to_num(cash)), count(status == 1) == 0

    def replay(self, flags):
        run = self.arrays(flags)
        status, cash, reached, close, end = run
        ledger = self.frame[["date","decision_ns","side","visit_ns"]].copy()
        ledger["status"], ledger["cash"], ledger["exit_ns"] = STATUS[status], cash, end
        ledger["eligible_reached"], ledger["close_request"] = reached, close
        daily, complete = self.daily(run)
        days = pd.DataFrame({"date": self.dates,"known_cash":daily,"complete":complete,
                             "whole_cash":np.where(complete,daily,np.nan)})
        def count(mask):
            return np.bincount(self.day, weights=mask, minlength=len(self.dates)).astype(int)
        days["planned"] = count(np.ones(len(status)))
        for code,name in enumerate(STATUS):
            days[name] = count(status==code)
        days["eligible_reached"] = count(reached)
        days["close_requests"] = count(close)
        days["known_closes"] = count(close & (status==0))
        return ledger, days


def past_probabilities(frame, rates):
    """Use only the historical counts and the covariates known at the visit."""
    if (rates.n < rates.closes).any() or (rates.closes < 0).any() or rates.n.sum() <= 0:
        raise ValueError("invalid past close frequencies")
    out = np.zeros(len(frame))
    for i,r in enumerate(frame.itertuples()):
        if not r.eligible:
            continue
        side = rates.side.eq(r.side)
        early = rates.early.eq(r.lag_min <= 5)
        wide = rates.wide.eq(r.spread_r >= .25)
        for mask in (side & early & wide, side & early, side, np.ones(len(rates),bool)):
            group = rates.loc[mask]
            if group.n.sum() >= 10 or np.all(mask):
                out[i] = group.closes.sum()/group.n.sum()
                break
    return out


def assignments(model, eligible, strata, seed, limit):
    """Assign the same candidate request counts in each stratum, without outcomes."""
    groups = []
    count = 1
    for code in np.unique(strata[eligible]):
        ix = np.flatnonzero(eligible & (strata==code))
        k = int(model[ix].sum())
        groups.append((ix,k))
        count *= math.comb(len(ix),k)
    def exact():
        for selection in itertools.product(*(itertools.combinations(ix,k) for ix,k in groups)):
            action = np.zeros(len(model),bool)
            for indices in selection:
                action[list(indices)] = True
            yield action
    def simulated():
        rng = np.random.default_rng(seed)
        for _ in range(limit):
            action = np.zeros(len(model),bool)
            for ix,k in groups:
                if k:
                    action[rng.choice(ix,k,replace=False)] = True
            yield action
    enumerate_all = count <= limit
    return exact() if enumerate_all else simulated(), count, enumerate_all


def paired_days(left, right):
    mask = left.complete.to_numpy() & right.complete.to_numpy()
    delta = (left.known_cash - right.known_cash).to_numpy()[mask]
    ans = dict(paired_complete_days=len(delta), paired_delta=float(delta.sum()) if len(delta) else np.nan,
               days_up=int(np.sum(delta>1e-8)),days_down=int(np.sum(delta< -1e-8)))
    ans["paired_mean_day"] = float(np.mean(delta)) if len(delta) else np.nan
    ans["lo_mean_day"],ans["hi_mean_day"] = np.nan,np.nan
    if len(delta)>1:
        pick = np.random.default_rng(SEED).integers(len(delta),size=(5000,len(delta)))
        ans["lo_mean_day"],ans["hi_mean_day"] = np.quantile(delta[pick].mean(axis=1),[.025,.975])
    return ans


def plot_accounts(daily, draws, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"parent_tp":"Закрыть на первом тейке", "hold":"Защищённое удержание",
             "model":"Решение модели"}
    colors = {"parent_tp":"#757575","hold":"#2166ac","model":"#b24c13"}
    fig,axes = plt.subplots(2,1,figsize=(10.6,7.5),gridspec_kw={"height_ratios":[2.2,1]},
                            layout="constrained")
    ax = axes[0]
    dates = pd.to_datetime(daily["model"].date).dt.strftime("%d.%m").tolist()
    for name,label in names.items():
        rows = daily[name]
        y = np.r_[0.,rows.known_cash.cumsum()]
        ix = np.arange(len(y))
        ax.plot(ix,y,label=label,color=colors[name],lw=2 if name!="model" else 2.7,
                ls="--" if name=="parent_tp" else "-",marker="." if name=="model" else None)
        missing = np.flatnonzero(~rows.complete.to_numpy())+1
        if len(missing):
            ax.scatter(ix[missing],y[missing],marker="x",s=55,color=colors[name],zorder=6)
    ax.axhline(0,lw=.9,c="#555555")
    ax.set_xticks(np.arange(len(dates)+1),["Старт",*dates],rotation=32,ha="right")
    incomplete = any(not daily[name].complete.all() for name in names)
    ax.set_title("Накопленная сумма известных закрытий, USD/oz" if incomplete
                 else "Накопленный результат полного счёта, USD/oz",loc="left")
    ax.set_ylabel("USD/oz")
    ax.legend(loc="best",frameon=False)
    ax.grid(axis="y",alpha=.22)
    bx=axes[1]
    modes=[("causal","Случайный по прошлым частотам"),
           ("matched_count","То же число решений"),
           ("matched_context","Та же частота внутри условий")]
    for i,(mode,label) in enumerate(modes):
        sample = draws.loc[draws["mode"].eq(mode),"known_cash"]
        if not len(sample):
            continue
        l,m,h = sample.quantile([.025,.5,.975])
        bx.hlines(i,l,h,color="#487878",lw=5)
        bx.plot(m,i,"o",ms=8,color="#164947")
    model_cash=daily["model"].known_cash.sum()
    bx.axvline(model_cash,color=colors["model"],lw=1.7,label="Итог модели")
    bx.set_yticks(np.arange(len(modes)),[m[1] for m in modes])
    bx.set_ylim(len(modes)-.5,-.5)
    bx.set_title("Разброс итогов случайных счетов (медиана и центральные 95%)",loc="left")
    bx.set_xlabel("Сумма известных закрытий, USD/oz" if incomplete else "Итог счёта, USD/oz")
    bx.legend(frameon=False,loc="upper right")
    bx.grid(axis="x",alpha=.2)
    title="GC · Решение при первом застое после тейка"
    if incomplete:
        title += "\nКрестом отмечены даты с неизвестной выплатой"
    fig.suptitle(title,fontsize=15)
    fig.savefig(output,dpi=150)
    plt.close(fig)


def report(paths, dates, rates, out, limit=10000):
    out.mkdir(parents=True,exist_ok=True)
    bank = Bank(paths, dates)
    f = bank.frame
    model = f.model_close.to_numpy(dtype=bool)
    probs = past_probabilities(f,rates)
    hold = np.zeros(len(f),bool)
    # Generator inputs are the seed and chronological origin index. An appended
    # future origin cannot change any earlier uniform or decision.
    first_random = np.random.default_rng(np.random.SeedSequence([SEED,0])).random(len(f)) < probs
    original = Bank(f.assign(eligible=False,model_close=False,
                             hold_cash=f.parent_cash,hold_exit_ns=f.parent_exit_ns),dates)
    ledgers, daily, summary = {},{},[]
    for name,source,flag in [("hold",bank,hold),("parent_tp",original,hold),
                             ("model",bank,model),("random_causal_seed0",bank,first_random)]:
        ledger, days = source.replay(flag)
        ledgers[name],daily[name] = ledger,days
        row = days[["planned","known","unknown","displaced","frozen","eligible_reached",
                    "close_requests","known_closes"]].sum().to_dict()
        known_cash = days.known_cash.sum()
        dd = closed_drawdown(ledger.cash.to_numpy())
        row.update(policy=name,dates=len(dates),complete_dates=days.complete.sum(),known_cash=known_cash,
                   whole_cash=known_cash if days.complete.all() else np.nan, observed_closed_drawdown=dd,
                   whole_closed_drawdown=dd if days.complete.all() else np.nan,
                   **paired_days(days,daily["hold"]))
        summary.append(row)
    output_ledger = pd.concat([a.assign(policy=n) for n,a in ledgers.items()],ignore_index=True)
    output_ledger.to_parquet(out/"ledger.parquet",index=False)
    pd.concat([a.assign(policy=n) for n,a in daily.items()],ignore_index=True).to_csv(out/"daily.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"accounts.csv",index=False)
    f[["date","decision_ns","side","visit_ns","eligible","model_close","lag_min","spread_r"]].assign(
        stratum=bank.strata, causal_random_probability=probs).to_parquet(out/"control_inputs.parquet",index=False)

    model_run = bank.arrays(model)
    model_day,model_good = bank.daily(model_run)
    hold_day,hold_good = bank.daily(bank.arrays(hold))
    def random_arms():
        for i in range(limit):
            rng = np.random.default_rng(np.random.SeedSequence([SEED,i]))
            yield rng.random(len(f)) < probs
    null_reports, draws = [],[]
    for mode, strata in [("causal",None),("matched_count",np.zeros(len(f),int)),("matched_context",bank.strata)]:
        if strata is None:
            stream,count,exact = random_arms(),None,False
        else:
            stream,count,exact = assignments(model,bank.eligible,strata,SEED,limit)
            def hist(mask):
                return np.bincount(strata[mask],minlength=8)
            reach_target,close_target = hist(model_run[2]),hist(model_run[3])
        rows, attempted = [],0
        for i,flags in enumerate(stream):
            attempted += 1
            sample = bank.arrays(flags)
            status,cash,reached,closed,_ = sample
            if strata is not None and (not np.array_equal(hist(closed),close_target)
                                       or not np.array_equal(hist(reached),reach_target)):
                continue
            amount,valid = bank.daily(sample)
            common = valid & model_good & hold_good
            known_cash = amount.sum()
            rows.append(dict(draw=i, close_requests=int(closed.sum()), eligible_reached=int(reached.sum()),
                             complete_dates=int(valid.sum()), paired_days=int(common.sum()),
                             known_cash=known_cash, whole_cash=known_cash if valid.all() else np.nan,
                             observed_closed_drawdown=closed_drawdown(cash),
                             random_minus_hold=float((amount-hold_day)[common].sum()) if common.any() else np.nan,
                             model_minus_random=float((model_day-amount)[common].sum()) if common.any() else np.nan))
        q=pd.DataFrame(rows)
        head=dict(mode=mode,possible_assignments=str(count) if count is not None else "",enumerated=exact,
                  attempted=attempted,matched=len(q),seed=SEED)
        if len(q):
            for field in ["close_requests","eligible_reached","known_cash","whole_cash","random_minus_hold",
                          "model_minus_random","paired_days","observed_closed_drawdown"]:
                valid=q[field].dropna()
                if len(valid):
                    for label,v in zip(["p025","median","p975"],valid.quantile([.025,.5,.975])):
                        head[field+"_"+label]=v
            deltas=q.model_minus_random.dropna()
            head["fraction_at_least_model"]=(deltas<=1e-8).mean() if len(deltas) else np.nan
            draws.append(q.assign(mode=mode))
        null_reports.append(head)
    pd.DataFrame(null_reports).to_csv(out/"controls.csv",index=False)
    all_draws=pd.concat(draws,ignore_index=True)
    all_draws.to_parquet(out/"draws.parquet",index=False)
    plot_accounts(daily,all_draws,out/"account_curve.png")
    (out/"spec.json").write_text(json.dumps(dict(dates=dates,seed=SEED,draws_or_limit=limit,
        strata=["side", "lag_min <= 5", "spread / structural R >= .25"],
        causal="Generator per seed and chronological parent row, probability from historical calibration",
        matched="Retrospective fixed action counts among eligible candidate rows, conditioned on equal reached "
                "and requested counts per stratum after full account replay; includes identical assignment",
        paired_cash="Per draw over dates fully observed for all three policies. Missing totals remain null.",
        unknown="One missing open position result freezes all subsequent parent requests for this date.",
        units="USD/oz; fills from native bid/ask, one unit, zero added commission"),indent=2),encoding="utf8")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paths",type=Path,default=ROOT/"paths.parquet")
    ap.add_argument("--rates",type=Path,default=ROOT/"model"/"calibration_rates.csv")
    ap.add_argument("--dates",nargs="+",required=True)
    ap.add_argument("--out",type=Path,default=ROOT/"accounts")
    args=ap.parse_args()
    report(pd.read_parquet(args.paths),args.dates,pd.read_csv(args.rates),args.out)
