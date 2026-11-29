"""Reconstruct decision inputs and the separate settlement stream from the included GC records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import native_math as source


HERE = Path(__file__).resolve().parent
NS = 10**9


def one_position(candidates, events, group, requested):
    """Consume only settlements already published at each candidate. Ties settle before new actions."""
    if not candidates.signal_ns.is_monotonic_increasing:
        raise ValueError("Candidates must be ordered by physical clock and queue priority")
    events = events.sort_values(["closed_ns", "origin_id"], kind="stable")
    if events.origin_id.duplicated().any() or (events.closed_ns < 0).any():
        raise ValueError("Provide a single final native settlement per resolved shadow candidate")
    published = events[["closed_ns", "origin_id"]].itertuples(index=False, name=None)
    next_event = next(published, None)
    active = {}
    owned = {}
    selected = np.zeros(len(candidates), dtype=bool)
    for i, (now, oid) in enumerate(zip(candidates.signal_ns, candidates.origin_id)):
        while next_event is not None and next_event[0] <= now:
            old = next_event[1]
            key = owned.pop(old, None)
            if key is not None and active[key][0] == old:
                del active[key]
            next_event = next(published, None)
        if not requested[i]:
            continue
        key = group[i]
        position = active.get(key)
        if position is not None and position[1] > now:
            continue
        if position is not None:
            owned.pop(position[0], None)
        active[key] = (oid, now + 901 * NS)
        owned[oid] = key
        selected[i] = True
    return selected


def minute_inputs(manifest, cutoff=None):
    bars = []
    for utc, selector in manifest["market"].items():
        native = HERE / "native"
        b = pd.read_parquet(native / f"bars_{utc}.parquet").sort_values("t_ns")
        tr = pd.read_parquet(native / f"trades_{utc}.parquet")
        if cutoff is not None:
            b = b[b.available_ns <= cutoff].copy()
            tr = tr[tr.ts_recv <= cutoff]
        t = b.t_ns.to_numpy()
        clock = tr.ts_recv.to_numpy()
        assert np.all(np.diff(clock) >= 0)
        left, right = clock.searchsorted(t - source.MIN, "right"), clock.searchsorted(t, "right")
        qty, px, side = tr["size"].to_numpy(), tr.price.to_numpy(), tr.side.to_numpy()
        signed_volume = qty * np.select([side == 66, side == 65], [1, -1], 0)
        for name, values in [("qty", qty.astype(np.int64)), ("turnover", px * qty), ("imb", signed_volume)]:
            cumulative = np.r_[0, values.cumsum()]
            b[name] = cumulative[right] - cumulative[left]
        b["valid"] &= b.coverage.ge(.98) & b.l.gt(0) & b.h.ge(b.l)
        b["utc_date"], b["symbol"], b["selector_ns"] = utc, selector["symbol"], selector["selection_available_ns"]
        if not b.empty:
            bars.append(b)
    return pd.concat(bars, ignore_index=True)


def rebuild(cutoff=None):
    manifest = json.loads((HERE / "native/example.json").read_text())
    cols = json.loads((HERE / "schema.json").read_text())
    prior = pd.read_parquet(HERE / "native/prior_observed_day.parquet")
    catalog = source.example_catalog(manifest)
    frames = []
    for day in manifest["days"]:
        if cutoff is not None and source.session_bounds_ns(day)[0] > cutoff:
            break
        rows, summaries, _, _ = source.day_rows(day, catalog, cutoff=cutoff)
        if rows:
            frame = pd.DataFrame(rows)
            source.add_previous(frame, prior)
            frames.append(frame)
        if summaries:
            prior = pd.concat([prior, pd.DataFrame(summaries)], ignore_index=True)
    if not frames:
        raise ValueError("The requested prefix ends before any native candidate")
    all_rows = pd.concat(frames, ignore_index=True).sort_values(["signal_ns", "scale", "family"]).reset_index(drop=True)
    assert not all_rows.duplicated(["signal_ns", "family", "scale"]).any()
    all_rows["origin_id"] = manifest["first_origin_id"] + np.arange(len(all_rows))
    events = all_rows.loc[all_rows.exit_ns.ge(0), ["origin_id", "exit_ns", "long", "short"]]
    events = events.rename(columns={"exit_ns": "closed_ns"}).sort_values(["closed_ns", "origin_id"]).reset_index(drop=True)
    families = list(zip(all_rows.scale, all_rows.family))
    keep = one_position(all_rows, events, families, np.ones(len(all_rows), dtype=bool))
    physical = all_rows[keep].reset_index(drop=True)
    bars = minute_inputs(manifest, cutoff=cutoff)
    features = source.generate(physical, bars)
    extra = [k for k in features if k.startswith(("c_", "t_", "o_")) or k == "session_bucket"]
    physical = pd.concat([physical, features[extra]], axis=1)
    physical["m_scale"], physical["m_side"] = physical.scale, physical.side
    physical["m_confirmation"] = physical.family.map({"trend2": 2, "trend3": 3})
    physical[cols["break_features"]] = physical[cols["break_features"]].astype(np.float32)
    inputs = physical[cols["identity"] + cols["break_features"]].copy()
    settled = events[events.origin_id.isin(inputs.origin_id)].reset_index(drop=True)
    return inputs, settled, len(all_rows)


if __name__ == "__main__":
    inputs, settled, raw_count = rebuild()
    print(f"{raw_count} published opportunities, {len(inputs)} mechanical slots, {len(settled)} observed settlements")
