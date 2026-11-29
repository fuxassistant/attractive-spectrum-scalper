"""Causal execution-delay stress on the single-contract, flatten-before-reversing policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .legacy_gc import DEST, day_tape
from .legacy_native_margin import run


def prepare():
    lats=[0,100,350,1000,5000]
    target=DEST/"delays"
    target.mkdir(exist_ok=True)
    if all((target/f"{x}ms.parquet").exists() for x in lats):
        return target
    base=pd.read_parquet(DEST/"schedule.parquet")
    def make(pair):
        day,g=pair
        raw=day_tape(day,{"symbol":g.symbol.iloc[0]},g.available_ms.to_numpy(),
                     {"d"+str(lat):lat for lat in lats})
        # Strictly verify both previously saved audit clocks and their depth.
        for before,after in (("dec","d0"),("fill","d100")):
            for feat in ("bid","ask","seg","bsize","asize"):
                assert np.allclose(g[before+"_"+feat],raw[after+"_"+feat],rtol=0,atol=1e-8,equal_nan=True)
        return raw
    with ThreadPoolExecutor(2) as ex:
        frames=list(ex.map(make,base.groupby("day",sort=True)))
    all_ts=pd.concat(frames,ignore_index=True)
    k=["day","symbol","available_ms"]
    for lat in lats:
        f=all_ts[k].copy()
        for feat in ("bid","ask","seg","bsize","asize"):
            f["dec_"+feat]=all_ts["d0_"+feat]
            f["fill_"+feat]=all_ts[f"d{lat}_"+feat]
        f.to_parquet(target/f"{lat}ms.parquet",index=False,compression="zstd")
    print("paired clocks at five delays",len(all_ts),flush=True)
    return target


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    a=p.parse_args()
    dest=prepare()
    for c in (.225,.1):
        for ms in (0,350,1000,5000):
            run(31,c,datetime.fromisoformat(a.until),tag=f"flat_{ms}ms",flat_first=True,
                market_file=dest/f"{ms}ms.parquet")
