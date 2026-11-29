"""Select a fixed exit contract, or skip, by historically observed cash at signal time."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research_results"
OUT = RESULTS / "poi_contact_decision"
ATLAS = RESULTS / "renko_passage_atlas"
sys.path.insert(0, str(ROOT / "experiments/renko_passage_atlas/models"))
from evaluate import account, block_indices

CELL = ["scale", "spread_band", "duration_band"]
DAY_NS = 86_400_000_000_000


def prepare(path, is_forward=False):
    frame = pd.read_parquet(path)
    parent = (ATLAS / "forward/parent.parquet" if is_forward else
              RESULTS / "gc_weekly_sequence_20261124/data/meta.parquet")
    features = ATLAS / ("forward/map_features.parquet" if is_forward else "map_features.parquet")
    spread = pd.read_parquet(parent, columns=["origin_id", "x_spread"])
    duration = pd.read_parquet(features, columns=["origin_id", "prior_seconds"])
    frame = frame.drop(columns=["x_spread", "prior_seconds"], errors="ignore")
    frame = frame.merge(spread, on="origin_id", validate="one_to_one")
    frame = frame.merge(duration, on="origin_id", validate="one_to_one")
    frame["spread_band"] = np.searchsorted([.3, 1.], frame.x_spread, side="left")
    frame["duration_band"] = frame.prior_seconds.gt(np.where(frame.scale.eq(2), 180, 900)).astype(int)
    missing = frame.x_spread.isna() | frame.prior_seconds.isna()
    frame.loc[missing, "duration_band"] = -1
    frame["poi_cash"] = np.where(frame.eligible, frame.close_cash, frame.hold_cash)
    frame["poi_exit_ns"] = np.where(frame.eligible, frame.close_exit_ns, frame.hold_exit_ns)
    frame["mature_ns"] = frame.entry_ns + 900_100_000_000
    return frame.sort_values(["signal_ns", "priority", "origin_id"]).reset_index(drop=True)


def lookup(history, cutoff):
    complete = history.hold_cash.notna() & history.poi_cash.notna() & history.duration_band.ge(0)
    past = history.loc[complete & history.mature_ns.lt(cutoff) &
                       history.signal_ns.ge(cutoff - 56 * DAY_NS)]
    assert past.empty or past.mature_ns.max() < cutoff
    rows = []
    for key, group in past.groupby(CELL, sort=True):
        if len(group) < 80 or group.date.nunique() < 12:
            continue
        y = group[["hold_cash", "poi_cash"]]
        mu = y.mean()
        residual = (y - mu).groupby(group.date).sum()
        days = len(residual)
        se = np.sqrt(residual.pow(2).sum() * days / (days - 1)) / len(y)
        lower = (mu - se).to_numpy()
        best = int(np.argmax(lower))
        rows.append(dict(zip(CELL, key), n=len(group), dates=days, last_mature=int(group.mature_ns.max()),
                         mean_hold=mu.iloc[0], mean_poi=mu.iloc[1], se_hold=se.iloc[0], se_poi=se.iloc[1],
                         plan=int((1, -1)[best]) if lower[best] > 0 else 0))
    return pd.DataFrame(rows, columns=CELL+["n","dates","last_mature","mean_hold","mean_poi","se_hold","se_poi","plan"])


def predictions(history, data, frozen=None):
    pieces, cuts = [], []
    for fold, group in data.groupby("fold_id", sort=True):
        cut = int(group.signal_ns.min()) if frozen is None else frozen
        assert cut <= group.signal_ns.min()
        bank = lookup(history, cut)
        cuts.append(bank.assign(fold_id=fold, cutoff_ns=cut))
        pred = group[["origin_id", *CELL]].merge(bank[[*CELL, "plan"]], on=CELL, how="left",
                                                  sort=False, validate="many_to_one")
        pieces.append(pred.set_index("origin_id").plan.fillna(0).astype(int))
    plan = pd.concat(pieces).loc[data.origin_id].to_numpy()
    return plan, pd.concat(cuts, ignore_index=True)


def portfolio(frame, plan, slot, dates):
    signal, entry, hold, poi = [frame[c].to_numpy() for c in ["signal_ns","entry_ns","hold_exit_ns","poi_exit_ns"]]
    # account accepts two exit clocks and a three-valued action. Here ±1 index plans, not trade sides.
    chosen = account(signal, entry, hold, poi, plan)
    cash = np.where(plan == 1, frame.hold_cash, frame.poi_cash)
    known = chosen & np.isfinite(cash)
    net = np.bincount(slot[known], weights=cash[known], minlength=len(dates))
    incomplete = np.bincount(slot[chosen & ~known], minlength=len(dates))
    return chosen, cash, net, incomplete


def evaluate(frame, plan, forward):
    slot, dates = pd.factorize(frame.date, sort=True)
    chosen, cash, net, incomplete = portfolio(frame, plan, slot, dates)
    ledger = frame.loc[chosen, ["origin_id","date","fold_id","side","signal_ns","eligible"]].copy()
    ledger["plan"] = plan[chosen]
    ledger["cash"] = cash[chosen]
    on_same_requests = portfolio(frame, np.abs(plan), slot, dates)
    strata = ["date" if forward else "fold_id", "scale", "family", "side", "session_bucket"]
    groups = list(frame.groupby(strata).indices.values())
    rng = np.random.default_rng(112703)
    null_net, null_unknown = [], []
    for _ in range(400):
        perm = plan.copy()
        for indices in groups:
            perm[indices] = rng.permutation(plan[indices])
        _, _, observed, unknown = portfolio(frame, perm, slot, dates)
        null_net.append(observed)
        null_unknown.append(unknown)
    null_net, null_unknown = np.array(null_net), np.array(null_unknown)
    clean = (incomplete == 0) & (null_unknown.sum(axis=0) == 0)
    difference = net - null_net.mean(axis=0)
    zero = np.zeros(len(dates))
    result = dict(proposals=len(frame), requested=int(np.count_nonzero(plan)), hold_requested=int((plan==1).sum()),
                  poi_requested=int((plan==-1).sum()), admitted=int(chosen.sum()),
                  actually_close_poi=int((chosen & (plan==-1) & frame.eligible.to_numpy()).sum()),
                  known=int(np.isfinite(cash[chosen]).sum()), unknown=int(incomplete.sum()),
                  known_cash=float(net.sum()), hold_on_same_requests=float(on_same_requests[2].sum()),
                  hold_on_same_requests_unknown=int(on_same_requests[3].sum()),
                  random_known_cash=float(null_net.sum(axis=1).mean()), random_mean_unknown=float(null_unknown.sum(axis=1).mean()),
                  complete_dates=int(clean.sum()), active_complete_dates=int(ledger.date.isin(dates[clean]).groupby(ledger.date).any().sum()),
                  complete_cash=float(net[clean].sum()), complete_random_cash=float(null_net[:,clean].sum(axis=1).mean()),
                  complete_delta=float(difference[clean].sum()),
                  complete_p=(1 + int((null_net[:,clean].sum(axis=1) >= net[clean].sum()-1e-9).sum()))/401)
    if not forward:
        weeks = frame.groupby("date",sort=True).fold_id.first().to_numpy()
        by_week = np.bincount(weeks,weights=np.where(clean,difference,zero), minlength=44)
        against_wait = np.bincount(weeks,weights=np.where(clean,net,zero), minlength=44)
        result["complete_delta_ci"] = np.quantile(by_week[block_indices()].sum(axis=1),[.025,.975]).tolist()
        result["complete_cash_ci"] = np.quantile(against_wait[block_indices()].sum(axis=1),[.025,.975]).tolist()
    by_day = pd.DataFrame(dict(date=dates, observed=net, unknown=incomplete, matched_mean=null_net.mean(axis=0),
                               common_complete=clean))
    return result, ledger, by_day


def main():
    folder = OUT / "entry_plan"
    folder.mkdir(exist_ok=True)
    history = prepare(OUT / "origins.parquet")
    forward = prepare(OUT / "forward.parquet", is_forward=True)
    test = history.loc[history.fold_id.ge(0)].reset_index(drop=True)
    frozen = int(test.loc[test.fold_id.eq(43),"signal_ns"].min())
    summary = {}
    for period, frame, cutoff in [("archive",test,None),("forward",forward,frozen)]:
        plan, bank = predictions(history,frame,cutoff)
        result, ledger, daily = evaluate(frame, plan, period=="forward")
        summary[period] = result
        ledger.to_parquet(folder/f"{period}_trades.parquet", index=False)
        bank.to_csv(folder/f"{period}_cells.csv", index=False)
        daily.to_csv(folder/f"{period}_days.csv",index=False)
        frame[["origin_id","signal_ns","fold_id"]].assign(plan=plan).to_parquet(folder/f"{period}_requests.parquet",index=False)
    (folder/"receipt.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
