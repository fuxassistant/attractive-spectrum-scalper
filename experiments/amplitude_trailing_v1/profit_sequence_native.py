"""Thirty observations spanning the last 60s, sampled by elapsed time or exact native book activity.

Focus on whether one-second aggregation erased intrasecond ordering. The measurement at a given
selected timestamp is the last published book at that timestamp. Future timestamps never select tokens.
"""
import argparse
import json
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_binary as B
from . import profit_data
from .profit_sequence_data import DEST,SOURCE,KEY,PRICE,FLOW,ORDERS,NS,save_json
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd
import pyarrow as pa


CLOCKS=["seconds","publication","price_change"]


def sample_times(gates,day,clock):
    left=gates-60*NS
    if clock=="seconds":
        return gates[:,None]+np.rint(np.linspace(-60*NS,0,30)).astype(np.int64)[None,:]
    qt=day.t_ns
    if clock=="publication":
        # Repeated publications at the same nanosecond count, then the price snapshot uses the last.
        eligible=qt
    elif clock=="price_change":
        final=np.r_[qt[1:]!=qt[:-1],True]
        ids=np.flatnonzero(final)
        prices=np.r_[True,(day.bid[ids][1:]!=day.bid[ids][:-1])|(day.ask[ids][1:]!=day.ask[ids][:-1])|
                     (day.segment[ids][1:]!=day.segment[ids][:-1])]
        eligible=qt[ids[prices]]
    else:
        raise ValueError(clock)
    begin=eligible.searchsorted(left,"right")
    end=eligible.searchsorted(gates,"right")
    n=np.maximum(end-begin-1,0)
    ix=begin[:,None]+np.rint(n[:,None]*np.linspace(0,1,30)).astype(np.int64)
    selected=eligible[np.clip(ix,0,len(eligible)-1)]
    selected=np.where((end>begin)[:,None],selected,left[:,None])
    selected[:,0]=left
    selected[:,-1]=gates
    return selected


def extract(m,day,fs,clock):
    gates=m.gate_ns.to_numpy(dtype=np.int64)
    times=sample_times(gates,day,clock)
    if np.any(np.diff(times,axis=1)<0) or (times>gates[:,None]).any() or (times<gates[:,None]-60*NS).any():
        raise AssertionError("Native sequence violates gate chronology")
    qt=day.t_ns
    ids=qt.searchsorted(times,"right")-1
    ix=np.maximum(0,ids)
    side=m.side.to_numpy()[:,None]
    risk=m.risk.to_numpy()[:,None]
    fresh=(ids>=0)&(day.segment[ix]>=0)&(day.segment[ix]==day.segment[ix[:,[-1]]])&(times-qt[ix]<=5*NS)
    if not fresh[:,-1].all():
        raise ValueError("Missing gate book")
    mid=(day.bid[ix]+day.ask[ix])*.5
    rel=side*(mid-mid[:,[-1]])/risk
    inc=np.column_stack([np.zeros(len(m)),np.diff(mid,axis=1)])*side/risk
    count=np.column_stack([np.zeros(len(m)),np.log1p(np.diff(ix,axis=1))])
    elapsed=np.column_stack([np.zeros(len(m)),np.diff(times,axis=1)/NS])
    inc[:,0]=np.nan
    count[:,0]=np.nan
    elapsed[:,0]=np.nan
    inc[:,1:]=np.where(fresh[:,:-1],inc[:,1:],np.nan)
    count[:,1:]=np.where(fresh[:,:-1],count[:,1:],np.nan)
    spread=(day.ask[ix]-day.bid[ix])/risk
    px=np.stack([rel,inc,spread,count,elapsed],axis=2)
    px[~fresh]=np.nan
    ft,epochs,admitted,stats=fs
    fids=ft.searchsorted(times,"right")-1
    fi=np.maximum(0,fids)
    ok=fresh&(fids>=0)&(ft[fi]<=times)&(times-ft[fi]<=2*NS)&admitted[fi]&(epochs[fi]==day.epoch[ix])
    imb,buy,sell,unknown,ab,aa,rb,ra,fb,fa,db,da,b30,s30=stats[fi].transpose(2,0,1)
    def ratio(x,y):return (x-y)/(x+y+1)
    fl=np.stack([side*imb,side*ratio(buy,sell),side*ratio(b30,s30),np.log1p(buy+sell),
        unknown/(buy+sell+unknown+1),side*ratio(db,da),np.log1p(db+da),side*ratio(ab,aa),side*ratio(rb,ra),side*ratio(fb,fa)],axis=2)
    fl[~ok]=np.nan
    features=np.concatenate([px,fl],axis=2).astype("float32")
    return features,times


def build(root):
    out=root/"native_micropaths"
    out.mkdir(exist_ok=True)
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    codehash=sha256(Path(__file__))
    receipts=[]
    for date in dates:
        folder=out/date
        folder.mkdir(exist_ok=True)
        receipt=folder/"receipt.json"
        if receipt.exists():
            done=json.loads(receipt.read_text())
            if done["source_sha"]!=codehash:
                raise ValueError("Native sequence source changed")
            receipts.append(done)
            continue
        m=pd.read_parquet(root/"tapes"/date/"meta.parquet")
        day=episodes.load_native(date)
        fs=profit_data.source_flow(date)
        stats=[]
        for clock in CLOCKS:
            x,times=extract(m,day,fs,clock)
            if len(m):
                # Same gate and flow endpoints as already audited one-second tapes.
                sec=np.load(root/"tapes"/date/"x.npy",mmap_mode="r")
                np.testing.assert_allclose(x[:,-1,len(PRICE):],sec[:,-1,len(PRICE):],equal_nan=True,rtol=0,atol=0)
                np.testing.assert_allclose(x[:,-1,2],sec[:,-1,2],equal_nan=True,rtol=0,atol=0)
                # Cut the raw native and flow files at one decision; reconstruction must match exactly.
                from dataclasses import replace
                j=len(m)//2
                gate=int(m.gate_ns.iloc[j])
                end=day.t_ns.searchsorted(gate,"right")
                ff=fs[0].searchsorted(gate,"right")
                prefix=replace(day,**{k:getattr(day,k)[:end] for k in ["t_ns","bid","ask","segment","epoch"]})
                short,tt=extract(m.iloc[[j]],prefix,tuple(v[:ff] for v in fs),clock)
                np.testing.assert_allclose(short[0],x[j],equal_nan=True,atol=0,rtol=0)
                np.testing.assert_array_equal(tt[0],times[j])
            np.save(folder/(clock+".npy"),x,allow_pickle=False)
            intervals=np.diff(times,axis=1)/NS
            stats.append(dict(clock=clock,n=len(m),subsecond_fraction=float((intervals<1).mean()) if len(m) else None,
                median_step_seconds=float(np.median(intervals)) if len(m) else None,sha=sha256(folder/(clock+".npy"))))
        done=dict(date=date,n=len(m),source_sha=codehash,meta_sha=sha256(root/"tapes"/date/"meta.parquet"),clocks=stats)
        save_json(receipt,done)
        receipts.append(done)
    save_json(out/"complete.json",dict(dates=dates,rows=sum(d["n"] for d in receipts),source_sha=codehash,prefix_end="2026-03-01",
        meanings=["signed mid to gate/R","signed move since previous sampled time/R","spread/R","log1p count native published books since previous token","elapsed seconds from previous token"]+FLOW))


def run(root,arches,seeds,device):
    local=root/"native_micropaths"
    dates=json.loads((local/"complete.json").read_text())["dates"]
    m=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet") for d in dates],ignore_index=True)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    for seed in seeds:
        for clock in CLOCKS:
            seq=np.concatenate([np.load(local/d/(clock+".npy")) for d in dates])
            for arch in arches:
                cfg=T.model_config(arch,seed=seed,seconds=30,objective="usd_binary",native_sampling=clock)
                for fold,(lo,hi) in T.FOLDS.items():
                    folder=root/"native_clock_cv"/(arch+"-"+M.signature(cfg))/fold
                    if (folder/"scored.json").is_file():
                        continue
                    fit,inner,val=T.split_indices(m,known,lo,hi,1)
                    bundle=B.binary_fit(m,seq,y,fit,inner,cfg,folder,device)
                    p,_=B.predict(m,seq,val,cfg,bundle,device)
                    prior=T.fit_prior(m,raw,y,fit)
                    stats,_,arms=T.metrics(m.iloc[val],raw[val],p,y[val],known[val],prior)
                    q=m.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
                    for name,arm in arms.items():
                        q["arm_"+name]=arm
                        q["delta_"+name]=raw[val,arm,0]-raw[val,0,0]
                    q.to_parquet(folder/"blocked_decisions.parquet",index=False)
                    pd.DataFrame(stats).to_csv(folder/"summary.csv",index=False)
                    save_json(folder/"scored.json",dict(cfg=cfg,fold=fold,fit_n=len(fit),val_n=len(val),known_val=int(known[val].sum())))
                    print("micropath",clock,arch,seed,fold,round(stats[-1]["mean_daily_delta_per_gate"],4),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps",nargs="+",choices=["build","train"])
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--arch",nargs="+",default=["summary","cnn"])
    p.add_argument("--seed",nargs="+",type=int,default=[171,719,1381])
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    a=p.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for step in a.steps:
        if step=="build":build(a.root)
        else:run(a.root,a.arch,a.seed,a.device)
