"""Pack supported native liquidation-mark paths for identical conditional fills.

Zero-order-hold compression removes equal marks but keeps the last supported
timestamp. All original validity, stale-quote and epoch breaks bound the path.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .build import write_json


def pack(args):
    date,study,out=args
    path=out/(date+".npz")
    if path.exists():
        return
    source=study/"days"/date
    origins=pd.read_parquet(source/"origins.parquet")
    entries=pd.read_parquet(source/"entries.parquet")
    data=entries.merge(origins[["origin_id","decision_ns","segment","width","lower","upper",
                "position_frac","mid","spread","iterations","center_shift_frac","width_change_frac"]],
                  on="origin_id",validate="many_to_one")
    chosen=data.side.eq(np.where(data.position_frac<=.5,1,-1))
    data=data[chosen].sort_values(["origin_id","entry_mode"]).copy()
    native=episodes.load_native(date)
    changes=np.flatnonzero(native.segment[1:]!=native.segment[:-1])+1
    endidx=np.r_[changes,len(native.t_ns)]
    times,moves,ends,refs=[],[],[],[]
    offset=0
    for row in data.itertuples(index=False):
        refs.append(offset)
        if row.entry_status!=1:
            ends.append(0)
            continue
        start=row.decision_ns+row.entry_offset_ns
        i=np.searchsorted(native.t_ns,start,side="right")-1
        idx=endidx[np.searchsorted(endidx,i,side="right")]
        if native.segment[i]!=row.segment:
            raise AssertionError("Fill crossed segment")
        till=min(native.t_ns[idx-1],start+540*episodes.NS)
        right=np.searchsorted(native.t_ns,till,side="right")
        ts=native.t_ns[i:right]
        mark=(native.bid[i:right] if row.side==1 else native.ask[i:right])
        final=np.r_[np.flatnonzero(ts[1:]!=ts[:-1]),len(ts)-1]
        quote=mark[final]
        take=np.r_[True,quote[1:]!=quote[:-1]]
        t=ts[final[take]].copy()-start
        t[0]=0
        # Signed ticks relative to the entry directly represent gross liquidation PnL.
        ticks=np.rint((quote[take]-row.entry_price)*row.side*10).astype(np.int32)
        times.append(t);moves.append(ticks);offset+=len(t)
        ends.append(till-start)
    refs.append(offset)
    data.to_parquet(out/(date+".parquet"),index=False,compression="zstd")
    temp=out/(date+".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream,t=np.concatenate(times) if times else np.array([],dtype="int64"),
                            mark=np.concatenate(moves) if moves else np.array([],dtype="int32"),
                            refs=np.array(refs,dtype=np.int64),support=np.array(ends,dtype=np.int64))
    temp.replace(path)


def build(study,out,jobs):
    prior=json.loads((study/"receipt.json").read_text())
    dates=json.loads((study/"protocol.json").read_text())["dates"]
    if max(dates)>="2026-05-01":
        raise ValueError("Outside data split")
    out.mkdir(parents=True,exist_ok=True)
    identity={"source":sha256(study/"receipt.json"),"code":sha256(Path(__file__)),"dates":dates}
    pp=out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=identity:
        raise ValueError("Unmatched prior generation")
    write_json(pp,identity)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(pack,[(d,study,out) for d in dates]))
    write_json(out/"complete.json",{d:{s:sha256(out/(d+s)) for s in [".npz",".parquet"]} for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args();build(a.study,a.out,a.jobs)
