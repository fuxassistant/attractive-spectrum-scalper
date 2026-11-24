"""As-of tapes at the first observed net +0.25R gate, stored independently of outcome targets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from . import profit_data


NS = 10**9
LENGTH = 90
KEY = ["date","origin_ns","scale_s","side","target_frac"]
STATIC = ["scale_s","side","target_frac","width","risk","relative_position","spread","iterations","center_crossings",
          "center_shift","width_change","outside","path_efficiency","live_age","entry_delay","live_net_r",
          "live_adverse_r","target_left_r","utc_sin","utc_cos"]
PRICE = ["mid_vs_gate_r","return_1s_r","spread_r","quote_count_log","quote_age"]
FLOW = ["book_imb","flow_5","flow_30","flow_activity","flow_unknown","book_depth","book_size",
        "book_add","book_remove","book_matched"]
ORDERS = [p[0] for p in json.loads((Path(__file__).parent/"profit_protocol.json").read_text())["treatments"]]
PROJECT = Path("research_results/amplitude_trailing_v1")
SOURCE = PROJECT/"profit_state_v1"
DEST = PROJECT/"profit_sequence_v1"


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x:x.item()),encoding="utf-8")


def load_live(dayfile):
    cols = list(dict.fromkeys(KEY+["gate_ns","entry_price","fill_offset"]+
                              [k for k in STATIC if k not in ("utc_sin","utc_cos")]))
    # Some empty days legitimately have no gate columns.
    schema = pq.ParquetFile(dayfile).schema_arrow.names
    known_cols = [k for k in cols if k in schema]
    frame = pd.read_parquet(dayfile,columns=known_cols)
    if "gate_ns" not in frame:
        raise ValueError("Missing gate clock")
    frame = frame[frame.gate_ns.ge(0)].copy()
    if len(frame) and set(known_cols)!=set(cols):
        raise ValueError(f"Missing known-at-gate fields on {dayfile.name}")
    for c in cols:
        if c not in frame:
            frame[c]=np.nan
    seconds = (frame.gate_ns//NS)%86400
    frame["utc_sin"] = np.sin(2*np.pi*seconds/86400)
    frame["utc_cos"] = np.cos(2*np.pi*seconds/86400)
    if frame.duplicated(KEY).any() or (frame.gate_ns < frame.origin_ns+frame.fill_offset).any():
        raise ValueError("Duplicate or impossible gate")
    return frame.sort_values(KEY).reset_index(drop=True)


def paths(live,day,flow_source):
    if live.empty:
        return np.empty((0,LENGTH,len(PRICE)+len(FLOW)),np.float32)
    # One extra historical endpoint is needed only for the first 1s return.
    gates = live.gate_ns.to_numpy(np.int64)
    clocks = gates[:,None] + NS*np.arange(-LENGTH,1,dtype=np.int64)
    index = np.searchsorted(day.t_ns,clocks,side="right")-1
    ix = np.maximum(0,index)
    gate_index = ix[:,[-1]]
    same_seg = (day.segment[ix] == day.segment[gate_index]) & (day.segment[ix]>=0)
    age = (clocks-day.t_ns[ix])/NS
    valid = (index>=0)&same_seg&(age>=0)&(age<=5)
    if not valid[:,-1].all():
        raise ValueError("Detector emitted gate without fresh native BBO")
    mid = (.5*(day.bid[ix]+day.ask[ix]))
    risk = live.risk.to_numpy()[:,None]
    side = live.side.to_numpy()[:,None]
    relative = side*(mid[:,1:]-mid[:,-1:])/risk
    inc = side*np.diff(mid,axis=1)/risk
    inc[~valid[:,:-1]] = np.nan
    spread = (day.ask[ix[:,1:]]-day.bid[ix[:,1:]])/risk
    count = np.log1p(np.diff(index,axis=1))
    count[~valid[:,:-1]] = np.nan
    price = np.stack([relative,inc,spread,count,age[:,1:]],axis=2)
    price[~valid[:,1:]] = np.nan

    ts,epochs,admitted,raw = flow_source
    fj = np.searchsorted(ts,clocks[:,1:],side="right")-1
    fx = np.maximum(fj,0)
    flow_age = clocks[:,1:]-ts[fx]
    ok = (fj>=0)&valid[:,1:]&(epochs[fx]==day.epoch[ix[:,1:]])&admitted[fx]&(flow_age>=0)&(flow_age<=2*NS)
    imb,buy,sell,unknown,ab,aa,rb,ra,fb,fa,db,da,b30,s30 = raw[fx].transpose(2,0,1)
    def ratio(a,b):
        return (a-b)/(a+b+1)
    flow = np.stack([side*imb, side*ratio(buy,sell), side*ratio(b30,s30), np.log1p(buy+sell),
                     unknown/(buy+sell+unknown+1),side*ratio(db,da),np.log1p(db+da),side*ratio(ab,aa),
                     side*ratio(rb,ra),side*ratio(fb,fa)],axis=2)
    flow[~ok] = np.nan
    result = np.concatenate([price,flow],axis=2).astype("float32")
    if np.isinf(result).any() or not np.allclose(result[:,-1,0],0):
        raise ValueError("Invalid extraction")
    return result


def build_dates(source=SOURCE,out=DEST):
    """Read gate X columns and independent source tape only; day checkpoints are atomic and hash-bound."""
    source,out = Path(source),Path(out)
    dates = json.loads((source/"protocol.json").read_text())["dates"]
    if max(dates)>="2026-05-01":
        raise ValueError("Source contains sealed period")
    base = out/"tapes"
    base.mkdir(parents=True,exist_ok=True)
    code_sha = sha256(Path(__file__))
    gate_cfg_sha = sha256(source/"protocol.json")
    receipts=[]
    for date in dates:
        gate_file = source/"days"/(date+".parquet")
        folder = base/date
        if folder.exists():
            done=json.loads((folder/"receipt.json").read_text())
            if done["source_sha"]!=code_sha or done["gate_cfg_sha"]!=gate_cfg_sha or done["gate_file_sha"]!=sha256(gate_file):
                raise RuntimeError("Changed tape identity: "+date)
            receipts.append(done)
            continue
        live = load_live(gate_file)
        day = episodes.load_native(date)
        source_flow = profit_data.source_flow(date)
        seq = paths(live,day,source_flow)
        # Independent cross-check final-frame values against the already frozen pointwise implementation.
        if not live.empty:
            exact = np.linspace(0,len(live)-1,min(7,len(live)),dtype=int)
            for j in exact:
                r = live.iloc[j]
                gate = int(r.gate_ns)
                at = np.searchsorted(day.t_ns,gate,"right")-1
                f = profit_data.flow_at(gate,day.epoch[at],int(r.side),source_flow)
                np.testing.assert_allclose(seq[j,-1,len(PRICE):],[f[k] for k in FLOW],rtol=1e-5,atol=1e-6,equal_nan=True)
            # Truncation at one gate must not perturb any sample or gap mask of this history.
            from dataclasses import replace
            j = int(exact[len(exact)//2])
            gate = int(live.gate_ns.iloc[j])
            hi = day.t_ns.searchsorted(gate,"right")
            prefix = replace(day,**{k:getattr(day,k)[:hi] for k in ["t_ns","bid","ask","segment","epoch"]})
            fi = source_flow[0].searchsorted(gate,"right")
            pr = paths(live.iloc[[j]],prefix,tuple(a[:fi] for a in source_flow))
            np.testing.assert_allclose(pr[0],seq[j],equal_nan=True,rtol=0,atol=0)
        temp=base/(date+".building-"+str(os.getpid()))
        temp.mkdir()
        np.save(temp/"x.npy",seq,allow_pickle=False)
        live.to_parquet(temp/"meta.parquet",index=False)
        feature_file=episodes.ROOT/episodes._development_catalog()[date]["features"]/"features.parquet"
        count = len(live)
        obs = np.isfinite(seq).mean(axis=(0,1)).tolist() if count else [None]*seq.shape[2]
        receipt=dict(date=date,n=count,known_fraction=obs,source_sha=code_sha,gate_cfg_sha=gate_cfg_sha,
                     gate_file_sha=sha256(gate_file),quote_sha=day.source_sha256,flow_sha=sha256(feature_file),
                     x_sha=sha256(temp/"x.npy"),meta_sha=sha256(temp/"meta.parquet"),prefix_checked=bool(count))
        save_json(temp/"receipt.json",receipt)
        temp.rename(folder)
        receipts.append(receipt)
        if len(receipts)%10==0:
            print(len(receipts),date,sum(p["n"] for p in receipts),flush=True)
    save_json(out/"tapes_complete.json",dict(dates=dates,days=receipts,n=sum(p["n"] for p in receipts),
            length=LENGTH,price=PRICE,flow=FLOW,keys=KEY,static=STATIC))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--out",type=Path,default=DEST)
    args=parser.parse_args()
    build_dates(args.source,args.out)
