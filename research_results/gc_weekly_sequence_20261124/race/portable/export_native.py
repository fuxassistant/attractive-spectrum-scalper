"""Repository-side exporter of the minimum native records needed for the two-day replay."""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
OLD = RUN.parent / "gc_session_trend_20261124"
SOURCE = OLD / "data/build.py"
FEATURES = OLD / "features/build_features.py"
DAYS = ["2026-08-31", "2026-09-01"]


def extract(path, names):
    source = path.read_text(encoding="utf-8")
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    return "\n\n\n".join(ast.get_source_segment(source, nodes[n]) for n in names)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(df, name):
    df.to_parquet(HERE / "native" / name, compression="zstd", index=False)


def main():
    (HERE / "native").mkdir(exist_ok=True)
    source = load(SOURCE, "original_native_builder")
    raw = source.specialist.raw
    repo = OLD.parents[1]
    calendar = raw.session_hours
    fns = extract(SOURCE, ["ratio", "flow_features", "cash_at_signal", "day_rows", "add_previous"])
    fns = (fns.replace("specialist.raw.session_hours.session_bounds_ns", "session_bounds_ns")
           .replace("specialist.raw.runs", "runs").replace("specialist._crossings", "crossings"))
    geometry = extract(repo / "spectrum/features/renko.py", ["_crossings"]).replace("def _crossings", "def crossings")
    sessions = extract(Path(calendar.__file__), ["session_bounds", "session_bounds_ns"])
    context = extract(FEATURES, ["cut_points", "bounds", "safe_ratio", "traces", "context", "generate"])
    context = context.replace("pretrain.build.session_hours.session_bounds_ns", "session_bounds_ns")
    template = (HERE / "adapter_header.txt").read_text(encoding="utf-8")
    (HERE / "native_math.py").write_text("\n\n\n".join([template, sessions, geometry, fns, context]) + "\n", encoding="utf-8")
    catalog = raw.replay.source_catalog()
    provenance = []
    market = {}
    for day in DAYS:
        lo, hi = calendar.session_bounds_ns(day)
        starts = pd.Timestamp(lo, tz="UTC").normalize()
        ends = pd.Timestamp(hi - 1, tz="UTC").normalize()
        parts = []
        for date in pd.date_range(starts, ends).strftime("%Y-%m-%d"):
            if date not in catalog:
                continue
            q, _, _, _, sel = source.capture(catalog, date, lo, hi)
            rec, tr = catalog[date]
            for a, b in raw.runs(q):
                t, bid, ask, epoch = [q[k][a:b] for k in ["available_ns", "bid_nano", "ask_nano", "epoch"]]
                keep = np.r_[True, np.diff(bid) != 0] | np.r_[True, np.diff(ask) != 0]
                keep[-1] = True
                assert np.all(bid[keep] % 100_000_000 == 0) and np.all(ask[keep] % 100_000_000 == 0)
                parts.append(pd.DataFrame(dict(available_ns=t[keep], bid_tick=(bid[keep] // 100_000_000).astype(np.int32),
                    ask_tick=(ask[keep] // 100_000_000).astype(np.int32), epoch=epoch[keep],
                    segment_start=int(t[0]), utc_date=date)))
            if date in market:
                continue
            market[date] = {"symbol": sel["symbol"], "selection_available_ns": int(sel["selection_available_ns"])}
            adm = pd.read_parquet(Path(rec["features"]) / "features.parquet", columns=["available_ns", "epoch", "entry_allowed"])
            adm = adm.sort_values("available_ns", kind="stable").drop_duplicates("available_ns", keep="last")
            save(adm, f"admission_{date}.parquet")
            cols = ["available_ns","t_ns","epoch","valid","coverage","o","h","l","c"]
            bar = pd.read_parquet(Path(rec["market"]) / "bars.parquet", columns=cols)
            save(bar, f"bars_{date}.parquet")
            prints = pd.read_parquet(raw.replay.TRADES / "trades" / (date + ".parquet"), columns=["ts_recv","size","price","side"])
            save(prints, f"trades_{date}.parquet")
            provenance.append(dict(utc_date=date, symbol=sel["symbol"], capture=rec["key"],
                tape_bbo_sha256=rec["market_payloads"]["quotes.parquet"], tape_trades_sha256=tr["file"]["sha256"],
                admission_sha256=rec["feature_sha256"], bars_sha256=rec["market_payloads"]["bars.parquet"]))
        save(pd.concat(parts, ignore_index=True), f"quotes_{day}.parquet")
    prior = pd.read_csv(OLD / "data/sessions.csv")
    save(prior[prior.date.eq("2026-08-28")], "prior_observed_day.parquet")
    opportunities = pd.read_parquet(OLD / "data/opportunities.parquet", columns=["date", "origin_id"])
    first_id = int(opportunities.loc[opportunities.date < DAYS[0], "origin_id"].max() + 1)
    out = dict(days=DAYS, market=market, first_origin_id=first_id, capture_provenance=provenance)
    (HERE / "native/example.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Written native sample for", len(market), "UTC capture dates")


if __name__ == "__main__":
    main()
