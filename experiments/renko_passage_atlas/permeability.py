"""Freeze prior reversal landmarks and track first contact, passage and rejection."""
from bisect import bisect_left, bisect_right, insort
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "research_results"
BASE = RUN / "renko_passage_atlas"
OUT = BASE / "permeability"
sys.path.insert(0, str(RUN / "gc_renko100_20261123/data"))
import build as archive

NS = 10**9
SURFACES = {"actual": 0, "shift_down": -2_500_000_000, "shift_up": 2_500_000_000}


def snapshots(origins, events):
    records = []
    for (day, symbol), g in origins.groupby(["date", "symbol"]):
        prior = str((pd.Timestamp(day) - pd.offsets.BDay(1)).date())
        pool = events.loc[(events.symbol == symbol) & events.date.isin([str(day), prior]),
                          ["available_ns","level","scale"]].sort_values("available_ns")
        stream = iter(pool.itertuples(index=False))
        pending = next(stream, None)
        levels, scales = [], {}
        for o in g.sort_values("signal_ns", kind="stable").itertuples():
            while pending is not None and pending.available_ns <= o.signal_ns:
                price = int(round(pending.level * NS))
                if price not in scales:
                    scales[price] = 0
                    insort(levels, price)
                scales[price] |= {1:1, 2:2, 5:4, 10:8}[pending.scale]
                pending = next(stream, None)
            mid = int(round(o.mid * NS))
            for name, offset in SURFACES.items():
                for sign in [-1, 1]:
                    near = mid + sign * NS - offset
                    i = bisect_left(levels, near) if sign == 1 else bisect_right(levels, near) - 1
                    if not 0 <= i < len(levels):
                        continue
                    pivot = levels[i]
                    gap = sign * (pivot + offset - mid)
                    if gap > 6 * NS:
                        continue
                    mask = 0
                    for price in levels[bisect_left(levels, pivot-NS):bisect_right(levels, pivot+NS)]:
                        mask |= scales[price]
                    records.append((o.origin_id, name, sign, pivot+offset, gap/NS, mask.bit_count()))
    return pd.DataFrame(records, columns=["origin_id","surface","direction","level_nano",
                                          "approach_distance","n_scales"])


@njit
def trace(t, midpoint, entry, price, side):
    # Midpoints use twice the native price to avoid rounding half ticks.
    i = np.searchsorted(t, entry, side="right") - 1
    if i < 0 or entry > t[-1]:
        return -1, -1, 0
    target = 2 * price
    if side * (midpoint[i] - target) >= 0:
        return -1, -1, 1
    until = entry + 900 * NS
    end = np.searchsorted(t, until, side="right")
    j = i + 1
    while j < end and side*(midpoint[j] - target) < 0:
        j += 1
    if j == end:
        return -1, -1, 2 if t[-1] >= until else 3
    contact = t[j]
    if side*(midpoint[j] - target) >= 4*NS:
        return contact, contact, 4
    limit = contact + 300 * NS
    stop = np.searchsorted(t, limit, side="right")
    for k in range(j+1, stop):
        progress = side * (midpoint[k] - target)
        if progress >= 4*NS:
            return contact, t[k], 5
        if progress <= -4*NS:
            return contact, t[k], 6
    return contact, limit if t[-1] >= limit else -1, 7 if t[-1] >= limit else 8


STATUS = ["missing_entry","already_crossed","no_contact","unknown_before","jump_through",
          "pass","reject","timeout","unknown_after"]


def one_day(item, catalog):
    day, rows = item
    lo, hi = archive.session_hours.session_bounds_ns(day)
    result = []
    for utc, group in rows.groupby("utc_date"):
        tab = pq.read_table(Path(catalog[utc][0]["market"]) / "quotes.parquet", columns=archive.QCOL,
                            filters=[("available_ns", ">=", lo), ("available_ns", "<", hi)], use_threads=False)
        raw = {c:tab[c].to_numpy() for c in archive.QCOL}
        keep = np.r_[np.diff(raw["available_ns"]) != 0, True]
        q = {c:v[keep] for c,v in raw.items()}
        boundaries = {q["available_ns"][l]:(l,r) for l,r in archive.runs(q)}
        for start, batch in group.groupby("segment_start"):
            l, r = boundaries[start]
            t = q["available_ns"][l:r]
            mid = q["bid_nano"][l:r]+q["ask_nano"][l:r]
            keep = np.r_[True, np.diff(mid) != 0]
            keep[-1] = True
            t, mid = t[keep], mid[keep]
            for ix, entry, price, side in zip(batch.index, batch.entry_ns, batch.level_nano, batch.direction):
                at, end, outcome = trace(t, mid, entry, price, side)
                result.append((ix, at, end, STATUS[outcome]))
    return result


def compare(g):
    # Standardise the two contact populations with common mass in every stratum.
    g = g.copy()
    g["distance_bin"] = np.floor(g.approach_distance * 2).astype(int)
    keys = ["fold_id", "direction", "session_bucket", "distance_bin"]
    tab = g.groupby(keys + ["surface"]).did_pass.agg(["count","mean"]).unstack()
    rows = []
    rng = np.random.default_rng(2611)
    starts = rng.integers(0,44,(3000,11))
    draws = ((starts[:,:,None] + np.arange(4)) % 44).reshape(3000,44)
    for other in ["shift_down","shift_up"]:
        count = tab["count"][["actual",other]].dropna().min(axis=1)
        delta = (tab["mean"]["actual"]-tab["mean"][other]).loc[count.index]
        paired = pd.DataFrame({"mass":count, "weighted":count*delta}).groupby("fold_id").sum()
        paired = paired.reindex(range(44),fill_value=0)
        den = paired.mass.to_numpy()[draws].sum(axis=1)
        replicate = paired.weighted.to_numpy()[draws].sum(axis=1) / den
        lo,hi = np.quantile(replicate,[.025,.975])
        rows.append(dict(control=other, common_mass=int(count.sum()),
                         delta_pp=100*paired.weighted.sum()/count.sum(), lo_pp=100*lo, hi_pp=100*hi))
    return rows


def summarize(episodes):
    contacts = episodes[episodes.contact_ns >= 0].sort_values(["signal_ns","origin_id"])
    contacts = contacts.drop_duplicates(["symbol","surface","direction","level_nano","contact_ns"])
    resolved = contacts[contacts.outcome.isin(["pass","reject","timeout"])].copy()
    resolved["did_pass"] = resolved.outcome.eq("pass")
    resolved["scales"] = pd.cut(resolved.n_scales,[0,1,2,4], labels=["1","2","3–4"])
    resolved["reach_s"] = (resolved.contact_ns-resolved.entry_ns)/NS
    resolved["after_s"] = (resolved.outcome_ns-resolved.contact_ns)/NS
    summary = (resolved.groupby(["surface","scales"],observed=True).agg(
        contacts=("did_pass","size"), pass_pct=("did_pass",lambda v:100*v.mean()),
        reject_pct=("outcome",lambda v:100*v.eq("reject").mean()), time_to_contact_s=("reach_s","median"),
        time_to_outcome_s=("after_s","median")).reset_index())
    summary.to_csv(OUT/"summary.csv", index=False)
    contacts.groupby(["surface","outcome"]).size().to_csv(OUT/"unique_status.csv")
    comparison = []
    for scope, part in [("all",resolved),("multi",resolved[resolved.n_scales>=2])]:
        comparison.extend(dict(scope=scope, **r) for r in compare(part))
    pd.DataFrame(comparison).to_csv(OUT/"comparisons.csv", index=False)
    fig,(ax,when) = plt.subplots(1,2,figsize=(10,4.1))
    x=np.arange(3)
    for i,(name,title,color) in enumerate([("actual","Развороты","#166e70"),
                                  ("shift_down","Сдвиг −2,5","#8c8eb2"),("shift_up","Сдвиг +2,5","#cb8752")]):
        subset=summary[summary.surface==name].set_index("scales").reindex(["1","2","3–4"])
        ax.bar(x+(i-1)*.24,subset.pass_pct,.23,label=title,color=color)
        when.plot(x,subset.time_to_outcome_s,color=color,marker="o")
    for axis in (ax,when):
        axis.set_xticks(x,["1","2","3–4"])
        axis.set_xlabel("Число масштабов около уровня")
        axis.spines[["top","right"]].set_visible(False)
    ax.set_ylabel("Проход раньше отбоя, %")
    when.set_ylabel("Медиана секунд после касания")
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=[0,0,1,.9])
    fig.savefig(OUT/"atlas.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(comparison)
    return len(contacts),len(resolved)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    origins = pd.read_parquet(RUN/"gc_weekly_sequence_20261124/data/meta.parquet")
    origins = origins[origins.fold_id.ge(0)]
    assert len(origins) == 44200
    events = pd.read_parquet(BASE/"map_events.parquet")
    events["date"] = events.date.astype(str)
    assert (events.pivot_ns <= events.available_ns).all()
    snaps = snapshots(origins, events)
    info = ["origin_id","date","utc_date","symbol","segment_start","fold_id","session_bucket","entry_ns","signal_ns"]
    joined = snaps.merge(origins[info], on="origin_id", validate="many_to_one")
    catalog = archive.replay.source_catalog()
    blocks = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for records in pool.map(lambda g:one_day(g,catalog), joined.groupby("date")):
            blocks.extend(records)
    labels = pd.DataFrame(blocks,columns=["index","contact_ns","outcome_ns","outcome"]).set_index("index")
    episodes = joined.join(labels, validate="one_to_one")
    assert episodes.outcome.notna().all()
    episodes.to_parquet(OUT/"episodes.parquet",index=False)
    n,k = summarize(episodes)
    (OUT/"receipt.json").write_text(json.dumps(dict(origins=len(origins), rows=len(episodes),
        contacts_after_dedup=n, complete_nonjump_contacts=k, shifts=SURFACES),indent=2))


if __name__=="__main__":
    main()
