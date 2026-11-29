"""Collect distinct, causally anchored order-risk outcomes at the 4-to-2 signal and POI visit."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .dataset import OUT
from .macro_compute import risk_window, trade_inputs
from .macro_forecast import METRICS


def stages():
    original = trade_inputs().query("system == 'close'").copy()
    info = ["id", "day", "split", "signal", "deadline", "side"]
    initial = original[info].assign(stage="initial")
    path = pd.read_parquet(OUT / "touch_races.parquet")
    actual = path[path.anchor.eq("actual_mid") & path.radius.eq(3)]
    contact = actual[["id", "signal"]].merge(original[[c for c in info if c != "signal"]],
                    on="id", validate="one_to_one").assign(stage="touch")
    result = pd.concat([initial, contact], ignore_index=True).sort_values(["day", "signal", "stage", "id"])
    assert not result.duplicated(["id", "stage"]).any()
    assert pd.api.types.is_integer_dtype(result.signal)
    return result


def path_detail(data, signal):
    _, times, bids, asks, _ = data
    grid = signal - 11 * NS + np.arange(101, dtype=np.int64) * LAT
    idx = times.searchsorted(grid, "right") - 1
    mid = (bids[idx] + asks[idx]) / 20.
    spread = (asks[idx] - bids[idx]) / 10.
    step = np.diff(mid)
    moving = step[abs(step) > 1.e-8]
    gross = np.sum(abs(step))
    return dict(reversals=int(np.count_nonzero(moving[:-1] * moving[1:] < 0)),
                spread_changes=int(np.count_nonzero(abs(np.diff(spread)) > 1.e-8)),
                gross=gross, efficiency=abs(mid[-1] - mid[0]) / max(.05, gross))


def record(data, signal, side):
    raw, times, bids, asks, seg = data
    origin = index_at(raw, times, seg, signal)
    prefix = risk_window(data, signal - NS, 10, False)
    suffix = risk_window(data, signal, 10, True)
    fields = {"pre_" + k: prefix.get(k, np.nan) for k in METRICS}
    fields.update({"post_" + k: suffix.get(k, np.nan) for k in METRICS})
    if prefix:
        fields.update(path_detail(data, signal))
    now = (asks[origin] - bids[origin]) / 10. if origin >= 0 else np.nan
    actual = np.nan
    fill_spread = np.nan
    enter = index_at(raw, times, seg, signal + LAT)
    close = index_at(raw, times, seg, signal + 2 * LAT)
    if origin >= 0 and enter >= origin and seg[enter] == seg[origin]:
        fill_spread = (asks[enter] - bids[enter]) / 10.
        if close >= enter and seg[enter] == seg[close]:
            actual = (asks[enter] - bids[close]) / 10. if side > 0 else (asks[close] - bids[enter]) / 10.
    return dict(spread_now=now, prefix_ok=bool(prefix), suffix_ok=bool(suffix),
                actual_roundtrip=actual, fill_spread=fill_spread, **fields)


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    base = stages()
    records = []
    for n, (day, g) in enumerate(base.groupby("day", sort=True), 1):
        d = tape(day)
        for r in g.itertuples():
            records.append(dict(id=r.id, stage=r.stage, **record(d, int(r.signal), int(r.side))))
        if n % 40 == 0:
            print("POI risk native dates", n, flush=True)
    data = base.merge(pd.DataFrame(records), on=["id", "stage"], validate="one_to_one")
    data.to_parquet(OUT / "poi_quote_risk_data.parquet", index=False)
    (OUT / "poi_quote_risk_inventory.json").write_text(json.dumps(dict(
        days=base.day.nunique(), stages=base.stage.value_counts().to_dict(),
        prefix_known=int(data.prefix_ok.sum()), suffix_known=int(data.suffix_ok.sum()),
        full_entry_spreads=int(data.fill_spread.count()), roundtrips=int(data.actual_roundtrip.count()),
        latest_book_time_offset_ns=0, latest_prefix_grid_offset_ns=-int(NS), raw_workers=1
    ), indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
