"""Cross-check selected contact paths without compressed quotes or the first-passage loop."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from permeability import BASE, NS, OUT, RUN, archive, snapshots


def reference(clock, mid, row):
    entry = row.entry_ns
    rel = row.direction * (mid - 2 * row.level_nano)
    first = np.searchsorted(clock, entry, side="right")-1
    if first < 0 or entry > clock[-1]:
        return -1,-1,"missing_entry"
    if rel[first] >= 0:
        return -1,-1,"already_crossed"
    touching = (clock > entry) & (clock <= entry+900*NS) & (rel >= 0)
    if not touching.any():
        return -1,-1,("no_contact" if clock[-1] >= entry+900*NS else "unknown_before")
    j = np.flatnonzero(touching)[0]
    at = clock[j]
    if rel[j] >= 4*NS:
        return at,at,"jump_through"
    later = (clock > at) & (clock <= at+300*NS)
    decisive = later & (np.abs(rel) >= 4*NS)
    if not decisive.any():
        return (at,at+300*NS,"timeout") if clock[-1] >= at+300*NS else (at,-1,"unknown_after")
    k = np.flatnonzero(decisive)[0]
    return at,clock[k],("pass" if rel[k]>0 else "reject")


def main():
    z=pd.read_parquet(OUT/"episodes.parquet")
    sample=z.groupby(["outcome","surface","direction"],group_keys=False).sample(n=1,random_state=2611)
    meta=pd.read_parquet(RUN/"gc_weekly_sequence_20261124/data/meta.parquet").set_index("origin_id",drop=False)
    events=pd.read_parquet(BASE/"map_events.parquet")
    catalog=archive.replay.source_catalog()
    for (day,utc),block in sample.groupby(["date","utc_date"]):
        lo,hi=archive.session_hours.session_bounds_ns(day)
        table=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                            filters=[("available_ns",">=",lo),("available_ns","<",hi)])
        source={k:table[k].to_numpy() for k in archive.QCOL}
        keep=np.r_[np.diff(source["available_ns"])!=0,True]
        q={k:v[keep] for k,v in source.items()}
        runs={q["available_ns"][a]:(a,b) for a,b in archive.runs(q)}
        for r in block.itertuples():
            a,b=runs[r.segment_start]
            t=q["available_ns"][a:b]
            observed=reference(t,q["ask_nano"][a:b]+q["bid_nano"][a:b],r)
            assert observed==(r.contact_ns,r.outcome_ns,r.outcome)
            raw=snapshots(meta.loc[[r.origin_id]],events[events.available_ns<=r.signal_ns])
            selected=raw[(raw.surface==r.surface)&(raw.direction==r.direction)].iloc[0]
            assert selected.level_nano==r.level_nano and selected.n_scales==r.n_scales
    surfaces=z.pivot(index=["origin_id","direction"],columns="surface",values="level_nano").dropna()
    same=(surfaces.shift_up==surfaces.shift_down)
    result=dict(raw_cases=len(sample),states=int(sample.outcome.nunique()),prefix_cuts=len(sample),
                all_three_surfaces=len(surfaces),same_shifted_levels=int(same.sum()),
                same_shifted_fraction=same.mean())
    (OUT/"verification.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
