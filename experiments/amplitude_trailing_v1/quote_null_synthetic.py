"""Positive and placebo worlds with bounded native price steps and a visible regime cue."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import HERE, NS, organize, seeded, write_json

START="09:15"
END="14:45"
STRIDE=1800


def synthetic_day(date,placebo):
    utc0=pd.Timestamp(date,tz="UTC").value
    seconds=np.arange(15*3600+1,dtype=np.int64)
    clocks=utc0+seconds*NS
    centers=np.arange(9*3600+15*60,14*3600+45*60+1,STRIDE)
    rng=seeded("sensitivity-v1",date)
    busy=rng.permutation(np.repeat([0,1],len(centers)//2))
    reversal=busy.copy() if not placebo else seeded("placebo-regime-v1",date).permutation(busy)
    mid_ticks=np.full(seconds.size,30000,dtype=np.int64)
    labels={}
    for j,origin in enumerate(centers):
        window=np.arange(-420,661)
        signed=rng.choice([-1,1])
        width=rng.integers(45,75)
        path=np.full(len(window),.50)
        anchors=[-420,-360,-325,-285,-245,-210,-181]
        values=[.5,.50,0.,.55,1.,.48,.50]
        order=np.linspace(-180,-20,3+4*int(busy[j]))
        for k,tm in enumerate(order):
            anchors.append(tm)
            values.append(.08 if k%2==0 else .93)
        anchors.extend([0,10,20,26,42,68,86])
        values.extend([.34,.23,.09,.10,.29,.63,.81])
        if reversal[j]:
            anchors.extend([100,125,170,195,260,660])
            values.extend([.69,.35,-.20,-.26,.1,.5])
        else:
            anchors.extend([107,137,170,225,270,660])
            values.extend([.56,.32,.82,1.45,1.70,.5])
        path[:]=np.interp(window,anchors,values)
        # Bounded jitter, fixed per-tick move limit and flat segment endpoints.
        noise=rng.choice([-1,0,0,0,1],size=len(window))
        desired=np.rint(30000 + signed*(path-.50)*width + noise).astype(np.int64)
        prices=np.empty(len(window),dtype=np.int64)
        prior=30000
        for i,p in enumerate(desired):
            prior=int(max(prior-2,min(prior+2,p)))
            prices[i]=prior
        prices[0]=prices[-1]=30000
        mid_ticks[origin+window]=prices
        labels[utc0+int(origin)*NS]=(int(busy[j]),int(reversal[j]))
    if np.abs(np.diff(mid_ticks)).max()>2:
        raise AssertionError("Synthetic bounded-volatility control exceeded two ticks/second")
    day=episodes.NativeDay(date,"SYNTH",int(clocks[0]),clocks,(mid_ticks-1)/10.,(mid_ticks+1)/10.,
                           np.zeros(len(clocks),dtype=np.int32),np.ones(len(clocks),dtype=np.int32),
                           clocks,np.ones(len(clocks),dtype=bool),np.ones(len(clocks),dtype=np.int32),
                           5.,"planted quote generator","synthetic")
    return day,labels


def build(out,cfg,dates):
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(config=cfg,synthetic_grid=dict(start=START,end=END,stride_s=STRIDE),
               synthetic_spread_ticks=2,max_move_ticks_per_s=2,dates=dates,
               source_code={name:sha256(HERE/name) for name in ["quote_null_synthetic.py","quote_null_data.py",
                                                                "kernel.py","../amplitude_oracle_v1/episodes.py",
                                                                "../amplitude_oracle_v1/kernel.py"]}))
    days=out/"days"
    days.mkdir()
    receipts=[]
    for date in dates:
        folder=days/date
        folder.mkdir()
        xs=[];ys=[]
        for name,placebo in [("planted",False),("placebo",True)]:
            day,labels=synthetic_day(date,placebo)
            x,y=organize(day,name,cfg,start=START,end=END,stride=STRIDE)
            x["synthetic_busy"]=[labels[int(t)][0] for t in x.decision_ns]
            x["synthetic_reversal"]=[labels[int(t)][1] for t in x.decision_ns]
            xs.append(x)
            ys.append(y)
        for name,fragments in (("origins",xs),("exits",ys)):
            pd.concat(fragments,ignore_index=True).to_parquet(folder/(name+".parquet"),index=False,compression="zstd")
        receipts.append(dict(date=date,sha256={f.name:sha256(f) for f in folder.iterdir()}))
    write_json(out/"receipt.json",dict(status="COMPLETE",days=receipts,source=sha256(Path(__file__)),
                                       protocol_sha256=sha256(out/"protocol.json"),
                                       generator_seed="sensitivity-v1 and placebo-regime-v1 + date"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"quote_null_protocol.json").read_text())
    dates=[d for d in episodes.development_days() if "2025-10-01"<=d<"2026-05-01"]
    build(args.out,cfg,dates)
