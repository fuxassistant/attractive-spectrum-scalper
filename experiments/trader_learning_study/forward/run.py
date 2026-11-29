"""Evaluate frozen parent's side on its own fixed calendar, against two opposite legs."""
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.poi_stall_transfer import parent
from experiments.poi_stall_transfer.parent_audit import audit_day


OUT = Path("research_results/trader_learning_study/forward")
KEY = ["date", "decision_ns"]


def raw_inventory():
    pattern = re.compile(r"glbx-mdp3-(\d{8})(?:-(\d{8}))?\.mbo\.dbn\.zst$")
    records = []
    for archive in sorted(Path("data/raw").glob("GLBX*.zip")):
        with ZipFile(archive) as source:
            for name in source.namelist():
                match = pattern.fullmatch(name)
                if match:
                    start, end = match.groups()
                    records.append(dict(archive=archive.name, member=name, start=start, end=end or start))
    return pd.DataFrame(records)


def freeze(rows):
    orders = parent.parent_signals(rows, parent.load_models())
    original = pd.read_parquet(parent.OUT / "parents.parquet").sort_values(KEY)
    orders = orders.sort_values(KEY).reset_index(drop=True)
    np.testing.assert_array_equal(orders[KEY + ["side", "width"]], original[KEY + ["side", "width"]])
    np.testing.assert_allclose(orders.score, original.score, atol=1e-12, rtol=0)
    if not orders.decision_ns.diff().dropna().ge(3602 * 10**9).all():
        raise ValueError("overlapping reservations")
    return orders


def alternatives(orders, rows):
    own = orders.copy()
    own["plan"] = "chosen"
    mirror = orders.copy()
    mirror["plan"] = "mirror"
    mirror["side"] *= -1
    for name in ["take", "stop", "wide_stop"]:
        mirror[name] = mirror.bid + mirror.ask - mirror[name]
    keys = orders[KEY + ["side", "width"]].assign(side=-orders.side)
    route = keys.merge(rows, on=KEY + ["side"], validate="one_to_one")
    if len(route) != len(own):
        raise ValueError("missing opposite POI route")
    route["plan"] = "other_route"
    return pd.concat([own, mirror, route], ignore_index=True)


def summaries(legs):
    chosen = legs[legs.plan.eq("chosen")].set_index(KEY).sort_index()
    day_tables = []
    results = {}
    for name in ["mirror", "other_route"]:
        other = legs[legs.plan.eq(name)].set_index(KEY).sort_index()
        np.testing.assert_array_equal(chosen.index, other.index)
        p = pd.DataFrame({"side": chosen.side, "chosen": chosen.parent_cash, "opposite": other.parent_cash})
        p["long"] = p.chosen.where(p.side.eq(1), p.opposite)
        p["short"] = p.chosen.where(p.side.eq(-1), p.opposite)
        p["coin"] = (p.chosen + p.opposite) / 2
        p["gain"] = p.chosen - p.coin
        long_share = p.side.eq(1).groupby(level="date").transform("mean")
        p["side_mix"] = long_share * p.long + (1 - long_share) * p.short
        s = p.groupby(level="date")
        metrics = ["chosen", "opposite", "coin", "long", "short", "gain", "side_mix"]
        daily = s[metrics].sum(min_count=1)
        daily["slots"] = s.size()
        daily["pairs"] = s.gain.count()
        daily["plan"] = name
        day_tables.append(daily)
        full = daily[daily.pairs.eq(daily.slots)]
        rng = np.random.default_rng(11272026)
        gain = full.gain.to_numpy()
        boot = rng.choice(gain, size=(20000, len(gain)), replace=True).sum(axis=1)
        results[name] = dict(slots=len(p), known_pairs=int(p.gain.count()), full_days=len(full),
                             full_slots=int(full.slots.sum()), full_day_totals=full[metrics].sum().round(4).to_dict(),
                             gain_ci_day_bootstrap=np.quantile(boot, [.025, .975]).round(4).tolist(),
                             wins=int((p.gain>1e-8).sum()), losses=int((p.gain< -1e-8).sum()),
                             ties=int(p.gain.abs().le(1e-8).sum()), positive_full_days=int((gain>1e-8).sum()))
    return results, pd.concat(day_tables)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = raw_inventory()
    inventory.to_csv(OUT/"raw_inventory.csv", index=False)
    rows = pd.read_parquet(parent.OUT/"parent_routes.parquet")
    with threadpool_limits(2):
        orders = freeze(rows)
    plans = alternatives(orders, rows)
    executed = []
    for day, group in plans.groupby("date"):
        actual = parent.native_exits(group, parent.MAP/day/"quotes.parquet")
        checked = pd.DataFrame(audit_day(day, actual))
        np.testing.assert_allclose(checked.pnl.astype(float), actual.parent_cash, rtol=0, atol=1e-8, equal_nan=True)
        executed.append(actual)
    legs = pd.concat(executed, ignore_index=True)
    keys = KEY + ["plan", "side", "width", "take", "stop", "wide_stop", "entry_ns", "entry_px", "exit_ns", "exit_px", "exit_kind", "parent_cash"]
    legs[keys].to_csv(OUT/"legs.csv", index=False)
    archived = pd.read_parquet(parent.OUT/"parents.parquet").sort_values(KEY)
    chosen = legs[legs.plan.eq("chosen")].sort_values(KEY)
    np.testing.assert_allclose(chosen.parent_cash, archived.parent_cash, atol=1e-8, rtol=0, equal_nan=True)
    summary, days = summaries(legs)
    days.to_csv(OUT/"days.csv")
    dates = sorted(rows.date.unique())
    exposures = json.loads((parent.OUT/"sources.json").read_text())
    assert set(dates) == {entry["date"] for entry in exposures}
    receipt = dict(latest_raw=inventory.end.max(), transfer_dates=dates, scored_routes=len(rows),
                   date_exposure={r["date"]:r["source_exposure"] for r in exposures},
                   independent_verifications=len(legs), results=summary)
    (OUT/"receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
