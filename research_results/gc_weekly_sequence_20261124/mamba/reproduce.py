"""Audit frozen scores and print a physical decision-time example for an external weekly row."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import train as t


def load_config(name):
    return t.Config(**json.loads((t.HERE/"runs"/name/"config.json").read_text(encoding="utf-8")))


def one(d,model,cfg,pos):
    fold=int(d.meta.fold_id.iat[pos])
    assert fold>=0
    book=t.HERE/"runs"/cfg.name
    model.load_state_dict(torch.load(book/f"gen_{fold:02d}.pt",map_location=t.DEVICE,weights_only=True))
    outcome=t.predict(d,model,pos,pos+1,cfg)
    return outcome.iloc[0]


def audit(d):
    rows=[]
    selected=[0,4,9,15,23,31,36,43]
    for folder in sorted((t.HERE/"runs").iterdir()):
        stored=folder/"predictions.parquet"
        if not stored.exists():continue
        cfg=load_config(folder.name)
        model,_=t.initialized(d,cfg)
        table=pd.read_parquet(stored).set_index("origin_id")
        assert len(table)==len(d.meta)-d.folds[0]["test_start_idx"] and table.index.is_unique
        maxerr=0.
        max_single_row=0.
        single_side_flips=0
        for g in selected:
            f=d.folds[g]
            pos=(f["test_start_idx"]+f["test_stop"]-1)//2
            single=one(d,model,cfg,pos)
            original_start=f["test_start_idx"]+((pos-f["test_start_idx"])//256)*256
            original_stop=min(original_start+256,f["test_stop"])
            # Reproduce the exact original GEMM/conv shapes. Single-row prediction
            # can use a different CUDA kernel; its numerical drift is recorded separately.
            predicted=t.predict(d,model,original_start,original_stop,cfg).iloc[pos-original_start]
            original=table.loc[d.origin_ids[pos]]
            keys=["p_follow5","p_follow","p_follow30","p_reach5","p_reach","p_reach30","p_break","ev_follow","ev_invert"]
            if cfg.race:
                keys.extend(["race_follow_first","race_opp_first","race_flip_first","race_tie_follow",
                             "race_tie_opp","race_none","reach_after_flip_first","follow_after_flip_first_touch",
                             "race_reach","race_follow"])
            a=predicted[keys].to_numpy(float)
            b=original[keys].to_numpy(float)
            np.testing.assert_allclose(a,b,rtol=3e-5,atol=1e-5,equal_nan=True,
                err_msg=f"Exact original batch {folder.name}, generation {g}, origin {d.origin_ids[pos]}")
            maxerr=max(maxerr,float(np.nanmax(abs(a-b))))
            max_single_row=max(max_single_row,float(np.nanmax(abs(single[keys].to_numpy(float)-b))))
            single_side_flips+=int((single.p_follow>=.5)!=(original.p_follow>=.5))
        counts=pd.read_csv(folder/"generations.csv")
        rows.append(dict(variant=cfg.name,weeks=table.fold_id.nunique(),origins=len(table),
                         n_sampled=len(selected),max_replay_abs=maxerr,max_single_row_abs=max_single_row,
                         single_side_flips=single_side_flips,optimizer_steps=int(counts.steps.sum()),
                         epoch_examples=int(counts.n.sum()),parameters=sum(x.numel() for x in model.parameters())))
    pd.DataFrame(rows).to_csv(t.HERE/"verified_generations.csv",index=False)
    manifest={"arrays_sha256":stream_sha(t.DATA/"arrays.npz"),
              "bricks_sha256":stream_sha(t.HERE.parent/"path/bricks.npz"),
              "race_labels_sha256":stream_sha(t.DATA/"race_labels.parquet"),
              "flat_source_sha256":stream_sha(t.DATA/"flat/break_flat.parquet"),
              "files":{n:stream_sha(t.HERE/n) for n in ["train.py","mixer.py","mamba2_reference.py","nested_epochs.py"]},
              "normalizers":{n:stream_sha(t.HERE/n) for n in ["normalization.npz","brick_normalization.npz"]},
              "checks":len(rows),"forecasts_per_primary":len(d.meta)-d.folds[0]["test_start_idx"],
              "separate_folds":len(d.folds)}
    (t.HERE/"reproduction.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(manifest)


def stream_sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def inspect(d,origin,name):
    pos=int(np.flatnonzero(d.origin_ids==origin)[0])
    c=load_config(name)
    model,_=t.initialized(d,c)
    forecast=one(d,model,c,pos)
    with np.load(t.DATA/"arrays.npz") as bank: recent=bank["seq"][pos,-5:].astype(float)
    meta=d.meta.iloc[pos]
    facts=dict(variant=name,origin_id=origin,fold=int(meta.fold_id),observed_date=meta.date,
               signal_utc=pd.Timestamp(meta.signal_ns,unit="ns",tz="UTC").isoformat(),
               scale=meta.scale,family=meta.family,side=int(meta.side),spread=meta.x_spread,
               observed_minutes=int(meta.available_history_minutes),last_five_minutes=recent.tolist(),
               original_oof_break=float(.5+.5*d.risk[pos,0]) if d.risk[pos,1]>.5 else None,
               forecasts=forecast.to_dict())
    print(json.dumps(facts,indent=2,ensure_ascii=False,default=lambda x:x.item()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--origin",type=int)
    parser.add_argument("--variant",default="core")
    args=parser.parse_args()
    torch.set_num_threads(2)
    data=t.Archive()
    if args.origin is None:audit(data)
    else:inspect(data,args.origin,args.variant)
