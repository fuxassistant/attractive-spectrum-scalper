"""Matched CPU LSTM students of the actual OOF Mamba and HGB break teachers."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "mamba"))
import train as t


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sources(data):
    core = RUN / "mamba/runs/core"
    mamba = pd.read_parquet(core / "predictions.parquet", columns=["origin_id", "fold_id", "p_break"])
    assert not mamba.origin_id.duplicated().any()
    oof = data.meta.fold_id.ge(0).to_numpy()
    np.testing.assert_array_equal(mamba.origin_id, data.meta.origin_id[oof])
    np.testing.assert_array_equal(mamba.fold_id, data.meta.fold_id[oof])
    balanced = data.risk.cpu().numpy().copy()
    assert np.isfinite(mamba.p_break).all() and balanced[oof, 1].min() == 1
    stats = pd.read_csv(core / "generations.csv").groupby("generation").train_stop.max()
    for fold in data.folds:
        k = fold["fold_id"]
        start = fold["test_start_idx"]
        assert stats.loc[k] == fold["train_stop"] <= start
        assert data.meta.label_available_ns.iloc[:fold["train_stop"]].max() < data.meta.signal_ns.iat[start]
    base = np.zeros_like(balanced)
    base[oof, 1] = 1
    hgb = base.copy()
    hgb[oof, 0] = balanced[oof, 0]
    mb = base.copy()
    mb[oof, 0] = 2*mamba.p_break.to_numpy() - 1
    hashes = {str(p.relative_to(RUN)):sha(p) for p in [core/"predictions.parquet", core/"generations.csv",
                    RUN/"data/arrays.npz", RUN/"data/break_oof_weeks.csv", RUN/"data/folds.json"]}
    pd.DataFrame(dict(origin_id=data.origin_ids, fold_id=data.meta.fold_id, known=oof,
        hgb=np.where(oof,(1+hgb[:,0])/2,np.nan), mamba=np.where(oof,(1+mb[:,0])/2,np.nan))).to_parquet(
            HERE/"teacher_inputs.parquet", index=False)
    return {name:torch.from_numpy(arr) for name,arr in [("empty",base),("hgb",hgb),("mamba",mb)]},hashes


def student(data, bank, source, seed):
    name = f"student_{source}_{seed}"
    folder = HERE / "runs" / name
    folder.mkdir(parents=True,exist_ok=True)
    data.risk = bank[source]
    cfg = t.Config(name=name, width=16, lr=.0006, backbone="lstm", seed=seed)
    (folder/"config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf8")
    model,opt=t.initialized(data,cfg)
    with torch.no_grad():
        model.direction[0].weight[:,-2:].zero_()
    initial = state_digest(model)
    last = 0
    rows = []
    forecasts = []
    for bid, fold in enumerate(data.folds):
        stop = fold["train_stop"]
        sample = t.weekly_sample(last,stop,cfg,bid)
        weights = t.weekly_weights(data,sample,last,cfg)
        epochs = 8 if bid==0 else 3
        for epoch in range(epochs):
            torch.manual_seed(seed*10000 + 100*bid + epoch)
            stats = t.train_epoch(data,model,opt,sample,weights,cfg,bid,epoch,epochs)
            rows.append(dict(variant=name,fold_id=bid,epoch=epoch+1,train_stop=stop,**stats))
        pred = t.predict(data,model,fold["test_start_idx"],fold["test_stop"],cfg)
        pred["fold"] = fold["test_start"]
        pred["fold_id"] = bid
        pred["variant"] = name
        forecasts.append(pred)
        torch.save(model.state_dict(),folder/f"gen_{bid:02d}.pt")
        last = stop
        if bid%12==0: print(name,bid,flush=True)
    frame = pd.concat(forecasts,ignore_index=True)
    frame.to_parquet(folder/"predictions.parquet",index=False)
    pd.DataFrame(rows).to_csv(folder/"generations.csv",index=False)
    record=dict(name=name,initial_state_sha256=initial,parameters=sum(x.numel() for x in model.parameters()),
                hidden=model.mixers[0].hidden,folds=len(forecasts),total=len(frame))
    (folder/"verification.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print("complete",record,flush=True)
    return frame,record


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t.DEVICE="cpu"
    t.HERE=HERE
    data=t.Archive()
    bank,hashes=sources(data)
    parts=[]
    logs=[]
    for seed in [2183,7321]:
        this_seed = []
        for source in bank:
            folder=HERE/"runs"/f"student_{source}_{seed}"
            if (folder/"verification.json").is_file():
                frame=pd.read_parquet(folder/"predictions.parquet")
                log=json.loads((folder/"verification.json").read_text(encoding="utf8"))
            else:frame,log=student(data,bank,source,seed)
            parts.append(frame)
            logs.append(log)
            this_seed.append(frame[frame.fold_id.eq(0)].drop(columns="variant").reset_index(drop=True))
        for other in this_seed[1:]:pd.testing.assert_frame_equal(this_seed[0],other,check_exact=True)
        assert len(set(item["initial_state_sha256"] for item in logs[-3:]))==1
    result=pd.concat(parts,ignore_index=True)
    assert result.groupby("variant").origin_id.nunique().eq(44200).all() and len(result)==6*44200
    result.to_parquet(HERE/"predictions.parquet",index=False)
    for f in ["study.py","PROTOCOL_RU.md"]:hashes[f]=sha(HERE/f)
    (HERE/"verification.json").write_text(json.dumps(dict(runs=logs,hashes=hashes,october_mask_shared=4003,
        first_week_identical=True,device=t.DEVICE,torch_threads=torch.get_num_threads(),torch_version=torch.__version__),indent=2),encoding="utf8")


if __name__=="__main__":main()
