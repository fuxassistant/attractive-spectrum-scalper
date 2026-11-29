"""Frozen joint-favorable route player, with upstream features and executions kept separate."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.poi_exit_reentry.replay import load_native
from experiments.poi_route_risk.build import observations
from experiments.poi_route_risk.economics import reserve
from experiments.poi_route_risk.paths import trace
from experiments.poi_route_risk.prepare import CACHE, NS, OUT as TRAIN, ROOT, clock
from spectrum.market.calendar import MarketCalendar


OUT = Path("research_results/poi_stall_transfer")
MAP = OUT / "map"
KEY = ["decision_ns", "side"]
THRESHOLD = -0.2831451129817275
INPUT_PREFIXES = ("g_", "r50_", "r100_", "r200_", "r500_", "v_", "src_", "dst_")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_models():
    risk = joblib.load(TRAIN / "risk_models.joblib")["pre_mae80"]
    actions = joblib.load(TRAIN / "action_models.joblib")
    models = [(width, *actions["full", name]) for width, name in ((1, "base"), (2, "wide"))]
    columns = list(risk["features"])
    if any(not col.startswith(INPUT_PREFIXES) for col in columns):
        raise ValueError("Unrecognised input in saved route feature list")
    if any(list(cols) != columns for _, cols, _, _ in models):
        raise ValueError("Action and risk input schemas differ")
    return risk, models


def parent_signals(routes, fitted):
    """Admit both observable directions, then rank across the two stop widths."""
    risk, models = fitted
    if routes.empty:
        return routes.assign(width=pd.Series(dtype=int), score=pd.Series(dtype=float))
    if routes.duplicated(KEY).any() or not routes.side.isin([-1,1]).all():
        raise ValueError("Duplicate or invalid route")
    pairs = routes[routes.groupby("decision_ns").side.transform("size").eq(2)].copy()
    if pairs.empty:
        return pairs.assign(width=pd.Series(dtype=int), score=pd.Series(dtype=float))
    # A whole day's sparse event field can be absent if no such reaction was observed.
    x = pairs.reindex(columns=risk["features"])
    mae = np.maximum(0., risk["model"].predict(x) + risk["shift"])
    alternatives = []
    for width, _, value, kind in models:
        classes = list(kind.classes_)
        prob_stop = kind.predict_proba(x)[:,classes.index("stop")]
        fraction = mae / (width * pairs.g_risk.to_numpy())
        # Preserve subtraction order of the archived action forecast.
        score = value.predict(x) - .1 * prob_stop - .1 * np.clip(fraction - 1., 0., 4.)
        alternatives.append(pairs.assign(width=width, score=score))
    best = pd.concat(alternatives, ignore_index=True).sort_values(
        ["decision_ns", "score", "width", "side"], ascending=[True, False, True, True]
    ).drop_duplicates("decision_ns")
    return reserve(best, THRESHOLD).reset_index(drop=True)


def native_exits(picks, quote_file):
    """Price an already frozen list of orders; retain every unknown."""
    values = []
    if len(picks):
        tape = load_native(quote_file, int(picks.decision_ns.min()-16*NS),
                          int(picks.decision_ns.max()+3603*NS))
        for r in picks.itertuples():
            j = int(tape.t.searchsorted(r.decision_ns, side="right")-1)
            if j<0 or tape.group[j]<0 or tape.t[j]>r.decision_ns or r.decision_ns-tape.t[j]>15*NS:
                raise ValueError("Route has no matching supported decision-time quote")
            if tape.bid[j]!=round(r.bid*NS) or tape.ask[j]!=round(r.ask*NS):
                raise ValueError("Route and native quote disagree at decision")
            end = tape.ends[tape.ends.searchsorted(j, side="right")]
            result = trace(tape.t[j:end], tape.bid[j:end]/NS, tape.ask[j:end]/NS,
                           r.decision_ns, r.side, r.take, r.stop, r.wide_stop, 3600)
            name = "base" if r.width == 1 else "wide"
            values.append((result["entry_ns"], result["entry_px"], result[f"{name}_exit_ns"],
                           result[f"{name}_exit_px"], result[f"{name}_kind"], result[f"{name}_cash"]))
    cols = ["entry_ns","entry_px","exit_ns","exit_px","exit_kind","parent_cash"]
    out = pd.concat([picks.reset_index(drop=True), pd.DataFrame(values,columns=cols)], axis=1)
    out["planned_risk"] = out.g_risk*out.width if len(out) else pd.Series(dtype=float)
    if len(out):
        out["origin_id"] = out.decision_ns.astype(str)+"/"+out.side.astype(str)+"/"+out.width.astype(str)
    else:
        out["origin_id"] = pd.Series(dtype="str")
    return out


def route_inputs(source, cache, prev_cache, cutoff):
    records, _, counts = observations(source, cutoff, cache=cache, previous_cache=prev_cache)
    return pd.DataFrame(records), counts


def check_prefix(source, cache, prev_cache, routes, cols):
    """Slice the source map before compiling snapshots, then check the entire selected input vector."""
    checks = []
    clocks = routes.decision_ns.unique() if len(routes) else []
    if not len(clocks):
        return checks
    for cut in sorted(set([clocks[len(clocks)//3],clocks[2*len(clocks)//3]])):
        prefix, _ = route_inputs(source,cache,prev_cache,int(cut))
        want = routes[routes.decision_ns==cut].sort_values("side")
        got = prefix[prefix.decision_ns==cut].sort_values("side")
        np.testing.assert_array_equal(want[KEY], got[KEY])
        np.testing.assert_allclose(want.reindex(columns=cols),got.reindex(columns=cols),
                                   rtol=0,atol=1e-10,equal_nan=True)
        checks.append(dict(date=source["date"],decision_ns=int(cut),routes=len(want),features=len(cols)))
    return checks


def verify_admission(source, original, fitted):
    """Change only the GC observation admission clock on the last archived day."""
    day = source["date"]
    seconds = pd.read_parquet(CACHE/day/"seconds.parquet")
    t = pd.read_parquet(ROOT/"market"/source["key"]/"quotes.parquet",
                        columns=["available_ns"]).available_ns.to_numpy()
    grid = seconds.t.to_numpy()
    j = np.maximum(t.searchsorted(grid, side="right")-1,0)
    age = grid-t[j]
    native = (seconds.seg.ge(0) & (age>=0) & (age<=NS)
              & (grid>=clock(day,"08:00","Europe/London"))
              & (grid<clock(day,"17:00","America/New_York")) & ~MarketCalendar().closed(grid))
    slots = (grid%(900*NS)==0) & (grid<clock(day,"15:30","America/New_York"))
    old = seconds.entry.copy()
    with TemporaryDirectory() as work:
        parent = Path(work)
        folder = parent/day
        folder.mkdir()
        seconds.assign(entry=native).to_parquet(folder/"seconds.parquet",index=False)
        for name in ("bricks","zones"):
            pd.read_parquet(CACHE/day/(name+".parquet")).to_parquet(folder/(name+".parquet"),index=False)
        modified,_ = route_inputs(source,parent,CACHE,clock(day,"15:30","America/New_York"))
    a = original.set_index(KEY)
    b = modified.set_index(KEY)
    common = a.index.intersection(b.index)
    fields = fitted[0]["features"]
    np.testing.assert_allclose(a.reindex(index=common,columns=fields),b.reindex(index=common,columns=fields),
                               rtol=0,atol=1e-12,equal_nan=True)
    known_orders = parent_signals(original,fitted)
    native_orders = parent_signals(modified,fitted)
    order_key = KEY+["width"]
    n_shared = len(native_orders[order_key].merge(known_orders[order_key],validate="one_to_one"))
    return dict(old_slots=int((old&slots).sum()),native_slots=int((native&slots).sum()),
                added_slots=int((native&~old&slots).sum()),removed_slots=int((old&~native&slots).sum()),
                original_routes=len(original),native_routes=len(modified),common_routes=len(common),
                original_orders=len(known_orders),native_orders=len(native_orders),common_orders=n_shared,
                checked_fields=len(fields))


def verify_historical():
    models = load_models()
    routes = pd.read_parquet(TRAIN/"routes.parquet").query("date >= '2026-06-01'")
    received = parent_signals(routes,models)
    expected = pd.read_parquet(TRAIN/"decisions.parquet").query("policy=='joint_favorable'")
    np.testing.assert_array_equal(received[KEY+["width"]],expected[KEY+["width"]])
    np.testing.assert_allclose(received.score,expected.score,rtol=0,atol=1e-12)
    sources = json.loads((TRAIN/"sources.json").read_text())
    day = "2026-09-01"
    source = next(s for s in sources if s["date"]==day)
    built, _ = route_inputs(source,CACHE,CACHE,clock(day,"15:30","America/New_York"))
    picked = parent_signals(built,models)
    archived = expected[expected.date==day]
    np.testing.assert_array_equal(picked[KEY+["width"]],archived[KEY+["width"]])
    actual = native_exits(picked,ROOT/"market"/source["key"]/"quotes.parquet")
    cash = np.where(archived.width==1,archived.base_cash,archived.wide_cash)
    np.testing.assert_allclose(actual.parent_cash,cash,atol=1e-8,rtol=0,equal_nan=True)
    known = pd.read_parquet(Path("research_results/poi_exit_reentry/origins.parquet"),
                            filters=[("date","=",day),("joint_favorable","=",True)],
                            columns=KEY+["width","entry_ns","entry_px","exit_ns","exit_px"])
    left = actual[actual.parent_cash.notna()].sort_values(KEY)
    np.testing.assert_array_equal(left[known.columns], known.sort_values(KEY))
    return dict(archived_schedule=len(received),transfer_threshold=THRESHOLD,
                max_score_error=float(np.max(np.abs(received.score.to_numpy()-expected.score.to_numpy()))),
                reconstructed_date=day,reconstructed_signals=len(picked),
                admission_comparison=verify_admission(source,built,models),
                precheck=check_prefix(source,CACHE,CACHE,built,models[0]["features"]),
                model_sha256={n:digest(TRAIN/n) for n in ("risk_models.joblib","action_models.joblib")})


def transfer():
    sources = sorted(json.loads((OUT/"sources.json").read_text()),key=lambda r:r["date"])
    if not sources or any(s["date"]<="2026-09-01" for s in sources):
        raise ValueError("Transfer sources require later dates")
    models = load_models()
    schedules, all_routes, counts, prefixes = [], [], [], []
    for source in sources:
        day, previous = source["date"],source["previous"]
        prev_cache = MAP if previous and (MAP/previous/"seconds.parquet").is_file() else CACHE
        routes, stats = route_inputs(source,MAP,prev_cache,clock(day,"15:30","America/New_York"))
        all_routes.append(routes)
        picks = parent_signals(routes,models)
        prefixes.extend(check_prefix(source,MAP,prev_cache,routes,models[0]["features"]))
        schedule = native_exits(picks,MAP/day/"quotes.parquet")
        schedules.append(schedule)
        counts.append(dict(**stats,confirmed_orders=len(picks)))
        print(day,"parent schedule verified",len(picks),flush=True)
    schedule = pd.concat(schedules,ignore_index=True)
    if schedule.origin_id.duplicated().any():
        raise ValueError("Transfer parent key collision")
    if len(schedule) and (schedule.decision_ns.diff().dropna()<3602*NS).any():
        raise ValueError("Parent reservation overlap")
    pd.concat(all_routes,ignore_index=True).to_parquet(OUT/"parent_routes.parquet",index=False)
    schedule.to_parquet(OUT/"parents.parquet",index=False)
    (OUT/"parent_replay.json").write_text(json.dumps(dict(days=counts,prefix_checks=prefixes,
               usable_input_columns=models[0]["features"],freeze=THRESHOLD),indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["verify-historical","transfer"])
    args=p.parse_args()
    with threadpool_limits(2):
        if args.mode=="verify-historical":
            receipt=verify_historical()
            OUT.mkdir(exist_ok=True,parents=True)
            (OUT/"parent_historical_reproduction.json").write_text(json.dumps(receipt,indent=2))
            print(receipt)
        else:
            transfer()


if __name__=="__main__":
    main()
