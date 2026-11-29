"""Replay locked daily/weekly GRU updates when September episodes mature."""
import copy
import json

import numpy as np
import pandas as pd
import torch

from .dataset import OUT,RES,ROOT,run_day
from .evaluate import evaluate_files
from .train import ADAPT_EPOCHS,SCORES,SEEDS,encoded_score,mature_window,predict,train_epochs
from .transfer import FWD,SEALED,bundle_model,sha
from experiments.brick_risk_player.build import tape
from experiments.session_poi_profile.magnitude import excursion


def collect():
    events=pd.read_parquet(FWD/"inputs/contact_stream.parquet").query("bank=='clock'").copy()
    events["split"]="forward"
    batches=[[],[],[],[]]
    for day,ep in events.groupby("day"):
        d=tape(day)
        ep=ep.copy()
        ep["returned"]=[excursion(d,r.ns,r.deadline,r.side,r.center)[1] if r.stage=="leave" else np.nan
                        for r in ep.itertuples()]
        out=run_day((day,ep))
        for group,items in zip(batches,out):group.extend(items)
    rows=pd.DataFrame(batches[0]);rows["ret"]=rows.ret.where(rows.ret>=0)
    baseline=pd.read_parquet(OUT/"forward_scored_truth.parquet").set_index("id")
    first=rows[rows.n.eq(1)].set_index("origin")
    assert set(first.index)==set(baseline.index)
    for col in ["signal","ret","pnl4","pnl_inf","end4","end_inf"]:
        np.testing.assert_allclose(first[col],baseline.loc[first.index,col],equal_nan=True,rtol=0,atol=1e-8)
    return rows,dict(zip(["snap","renko","clock"],map(np.asarray,batches[1:])))


def run():
    receipt=json.loads(SEALED.read_text())
    for path,h in receipt["sha256"].items():
        if sha(ROOT/path)!=h: raise ValueError("Changed seal dependency "+path)
    torch.set_num_threads(2)
    extra,more=collect()
    old=pd.read_parquet(OUT/"rows.parquet")
    history=np.load(OUT/"streams.npz")
    f=pd.concat([old,extra],ignore_index=True)
    X={name:np.concatenate((history[name],more[name])) for name in more}
    fwd=f.split.eq("forward")
    scored=[];audits=[]
    for mode in ["geometry","gru"]:
        models,data=bundle_model(OUT/(mode+".pt"),f,X)
        for frequency in ["frozen","weekly","daily"]:
            key={"frozen":pd.Series(["forward"]*len(f),index=f.index),
                 "weekly":pd.to_datetime(f.day).dt.to_period("W-SUN").astype(str),"daily":f.day}[frequency]
            for group,obs in f[fwd].groupby(key[fwd]):
                first=obs.signal.min();begin=obs.day.min()
                ix=obs.index.to_numpy()
                past=np.flatnonzero(f.split.eq("train")) if frequency=="frozen" else mature_window(f,first,begin)
                assert f.day.iloc[past].max()<begin and (f.deadline.iloc[past]+100_000_000<first).all()
                ensemble=models
                if frequency!="frozen":
                    ensemble=copy.deepcopy(models)
                    for seed,m in zip(SEEDS,ensemble):
                        train_epochs(m,data,past,ADAPT_EPOCHS,.0004,seed)
                hist=np.mean([predict(m,data,past) for m in ensemble],axis=0)
                pred=np.mean([predict(m,data,ix) for m in ensemble],axis=0)
                target=obs[["id","day","signal","n","split"]].reset_index(drop=True).join(encoded_score(pred))
                target["mode"]=mode;target["strategy"]=frequency
                for scope,filter_ in [("first",f.n.iloc[past].to_numpy()==1),("all",np.ones(len(past),bool))]:
                    for j,col in enumerate(SCORES):
                        for q in [.25,.75]:
                            target[f"{scope}_{col}_q{int(100*q)}"]=np.quantile(hist[filter_,j],q)
                scored.append(target)
                audits.append(dict(mode=mode,strategy=frequency,group=group,start=begin,
                                   rows=len(past),last_day=f.day.iloc[past].max(),mature_ns=int((f.deadline.iloc[past]+100_000_000).max()),
                                   first_ns=int(first)))
    out=pd.concat(scored,ignore_index=True)
    for mode in ["geometry","gru"]:
        same=out[out["mode"].eq(mode)&out.strategy.eq("frozen")&out.n.eq(1)].copy()
        same["id"]=same.id.str.removesuffix("_1")
        audited=pd.read_parquet(OUT/(mode+"_forward_predictions.parquet")).set_index("id").loc[same.id]
        np.testing.assert_allclose(same.returned,audited.returned,rtol=1e-4,atol=1e-5)
    path=OUT/"forward_adaptive_predictions.parquet"
    out.to_parquet(path,index=False);extra.to_parquet(OUT/"forward_all_rows.parquet",index=False)
    pd.DataFrame(audits).to_csv(OUT/"forward_adaptive_folds.csv",index=False)
    calendar=pd.read_parquet(FWD/"inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    evaluate_files([path],extra,calendar,"forward_adaptive",old[old.split.eq("train")])


if __name__=="__main__":
    run()
