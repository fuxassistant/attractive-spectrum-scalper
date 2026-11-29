"""Restore the frozen two-seed forecast at a historical onset using its prefix only."""
import argparse

import numpy as np
import pandas as pd
import torch

from experiments.poi_route_risk.prepare import CACHE, NS
from .data import CHANNELS, CONTEXT, DISTANCES, EVENTS, HORIZONS, OFFSETS, OUT, Day
from .learn import Predictor, SEEDS, monotone_excursion, predict, transform


def restore(row):
    frame = pd.read_parquet(CACHE/row.date/"seconds.parquet", filters=[("t","<=",int(row.visit_ns))])
    day = Day(frame)
    i = len(frame)-1
    if i < 0 or day.t[i] != row.visit_ns or not day.supported(i):
        raise ValueError("No continuous as-of history for this onset")
    london = pd.Timestamp(row.date+" 08:00",tz="Europe/London").value
    x, low, high = day.window(i, (row.visit_ns-london)/(3600*NS))
    ctx = row[CONTEXT].to_numpy(dtype=np.float32)[None]
    with np.load(OUT/"scaling.npz") as stats:
        seq = torch.from_numpy(transform(x[None], (stats["sequence_center"],stats["sequence_scale"])))
        ctx = torch.from_numpy(transform(ctx, (stats["ctx_center"],stats["ctx_scale"])))
    weights = torch.load(OUT/"weights.pt",map_location="cpu",weights_only=True)
    preds = []
    torch.set_num_threads(2)
    for seed in SEEDS:
        model = Predictor(2*len(CHANNELS),2*len(CONTEXT))
        model.load_state_dict(weights[f"ssl_{seed}"])
        preds.append(predict(model,seq,ctx))
    levels, states = [[np.mean(pair,axis=0) for pair in zip(*(p[k] for p in preds))] for k in (0,1)]
    levels[1:] = [monotone_excursion(a,levels[0],j==1) for j,a in enumerate(levels[1:],1)]
    records = []
    for j, h in enumerate(HORIZONS):
        for k, d in enumerate(OFFSETS):
            leg = 1 if d>0 else 2
            m = np.where(DISTANCES == abs(d))[0][0]
            records.append(dict(minutes=h, offset=d, price=day.mid[i]+d*max(.5, high-low),
                                p_end_ge=levels[0][0,j,k+1:].sum(),p_visit=levels[leg][0,j,m+1:].sum()))
    return pd.DataFrame(records), dict(zip(EVENTS,[v[0] for v in states]))


def by_clock(date, utc):
    stamp = pd.Timestamp(f"{date} {utc}", tz="UTC").value
    found = pd.read_parquet(OUT/"origins.parquet",filters=[("visit_ns","==",stamp)])
    if len(found) != 1:
        raise ValueError("Choose an observed, unique POI onset on the UTC clock")
    return found.iloc[0]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date",required=True)
    cli.add_argument("--utc",required=True)
    args = cli.parse_args()
    levels, states = restore(by_clock(args.date,args.utc))
    print(levels.round(4).to_string(index=False))
    for name, p in states.items():
        print(name, p.round(4))
