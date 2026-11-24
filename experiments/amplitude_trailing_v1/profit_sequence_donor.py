"""Causal previous-session tape substitutes to test locality beyond the gate's current state."""
import argparse
import json
from pathlib import Path
import warnings

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from .profit_sequence_data import DEST,SOURCE
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def historical_neighbors(m,k=7):
    a=pd.DataFrame(dict(log_r=np.log(m.risk),log_age=np.log1p(m.live_age),log_wait=np.log1p(m.entry_delay),
        progress=m.live_net_r,adverse=m.live_adverse_r,left=m.target_left_r,
        pos=m.relative_position,sin=m.utc_sin,cos=m.utc_cos)).to_numpy(dtype=float)
    dates=sorted(m.date.unique())
    donors=np.full((len(m),k),-1,dtype=int)
    scores=np.full_like(donors,np.nan,dtype=float)
    keys=["scale_s","side","target_frac"]
    for day_i,date in enumerate(dates):
        if not day_i:
            continue
        previous=m[m.date.isin(dates[max(0,day_i-20):day_i])]
        current=m[m.date.eq(date)]
        for ident,ix in current.groupby(keys).groups.items():
            ref=previous
            for key,val in zip(keys,ident):
                ref=ref[ref[key].eq(val)]
            rid=ref.index.to_numpy()
            if len(rid)<k:
                continue
            rid=rid[np.isfinite(a[rid]).all(axis=1)]
            xi=np.asarray(ix)
            xi=xi[np.isfinite(a[xi]).all(axis=1)]
            if not len(xi) or len(rid)<k:
                continue
            mu=np.median(a[rid],axis=0)
            scale=np.maximum(np.quantile(a[rid],.75,axis=0)-np.quantile(a[rid],.25,axis=0),.10)
            tree=cKDTree((a[rid]-mu)/scale)
            dist,j=tree.query((a[xi]-mu)/scale,k=k,workers=1)
            donors[xi]=rid[j]
            scores[xi]=dist
    ok=donors[:,0]>=0
    if not np.all(m.date.to_numpy()[donors[ok,0]]<m.date.to_numpy()[ok]):
        raise AssertionError("Future donor")
    return donors,scores


def substitute(seq,donors,mode):
    if mode=="static_only":
        return np.zeros_like(seq)
    if mode=="endpoint_only":
        return np.broadcast_to(seq[:,[-1]],seq.shape)
    ok=donors[:,0]>=0
    out=np.full_like(seq,np.nan)
    indices=np.flatnonzero(ok)
    for a in range(0,len(indices),512):
        ids=indices[a:a+512]
        if mode=="historical_tape":
            out[ids]=seq[donors[ids,0]]
        elif mode=="historical_tape_live_endpoint":
            out[ids]=seq[donors[ids,0]]
            out[ids,-1]=seq[ids,-1]
        elif mode=="surprise":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                expected=np.nanmean(seq[donors[ids]],axis=1)
            out[ids]=seq[ids]-expected
        else:
            raise ValueError(mode)
    return out


def run(args):
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    m,s=M.read_x(dates,args.root)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    if not args.skip_reference_replication:
        protocol=json.loads(Path(__file__).with_name("profit_sequence_replication_protocol.json").read_text())
        for seed in protocol["repetitions"]:
            for arch,mode in protocol["families"]:
                cfg=T.model_config(arch,mode=mode,seconds=60,seed=seed)
                for fold in T.FOLDS:
                    T.trial(m,s,raw,y,known,cfg,fold,args.root,args.device)
    donors,dist=historical_neighbors(m)
    check=m[M.KEY].copy()
    check["donor_date"]=np.where(donors[:,0]>=0,m.date.to_numpy()[donors[:,0]],None)
    check["nearest_distance"]=dist[:,0]
    check["seventh_distance"]=dist[:,-1]
    check.to_parquet(args.root/"donor_coverage.parquet",index=False)
    for mode in args.controls:
        modified=substitute(s,donors,mode)
        for arch in args.arch:
            cfg=T.model_config(arch,seconds=60,seed=171,substitute=mode)
            for fold in T.FOLDS:
                T.trial(m,modified,raw,y,known,cfg,fold,args.root,args.device)
        del modified


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEST)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--arch",nargs="+",default=["summary","cnn","gru"])
    parser.add_argument("--controls",nargs="+",default=["static_only","endpoint_only","historical_tape","historical_tape_live_endpoint","surprise"])
    parser.add_argument("--skip-reference-replication",action="store_true",help="Omit the registered natural reference replications")
    run(parser.parse_args())
