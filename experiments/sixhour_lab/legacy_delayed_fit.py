"""Train on the same delayed foreign releases that the clock-sensitive strategy can actually read."""
import argparse
from datetime import datetime,timezone
import json
import os
import time

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream
from .legacy_corrected import fit_one


def create():
    base=SCRATCH/"correctday/cache"
    dest=SCRATCH/"delayedfeed/cache"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"manifest.json").is_file():
        return dest
    data=upstream("correctday_seed31_oneway0.225")
    from poi_strategy.external import build_external
    cfg=json.loads((RESULT/"seed31_oneway0.225/run_contract.json").read_text())["config"]
    fields,names,_=build_external(data.time-100,cfg["external"])
    raw_phase=np.load(base/"phase.npy",mmap_mode="r")
    y=data.X[:,data.manifest["feature_names"].index("price_return6_atr")].astype(float)
    original=data.manifest["feature_names"][179:215]
    assert names==original[:32]
    fac=fields[:,[names.index(f"external_{f}_return6") for f in ("fx","metals","equity","energy")]].astype(float)
    cut=pd.Timestamp(cfg["train_end"]).value//1000000
    mask=(data.time<cut)&(raw_phase>0)&np.isfinite(y)&np.isfinite(fac).all(axis=1)
    reaction=[]
    receipt=dict(receipt_lag_ms=100,cutoff=cut,latest_fit_ms=int(data.time[mask].max()),fit_rows=int(mask.sum()),beta={})
    for tag,cols in (("all",[0,1,2,3]),("nonmetal",[0,2,3])):
        z=np.column_stack([np.ones(mask.sum()),fac[mask][:,cols]])
        beta=np.linalg.solve(z.T@z+np.diag([0.]+[10.]*len(cols)),z.T@y[mask])
        estimate=beta[0]+fac[:,cols]@beta[1:]
        reaction.extend([estimate.astype(np.float32),(y-estimate).astype(np.float32)])
        receipt["beta"][tag]=beta.tolist()
    audit=pd.read_parquet(RESULT/"external_release_delay.parquet")
    ids=np.asarray(data.time).searchsorted(audit.available_ms.to_numpy())
    assert np.allclose(fields[ids],audit[names].to_numpy(),rtol=1e-5,atol=4e-5,equal_nan=True)
    full=np.lib.format.open_memmap(dest/"X.partial","w+",dtype=np.float32,shape=data.X.shape)
    for i in range(0,len(y),32768):
        s=slice(i,i+32768)
        full[s]=data.X[s]
        full[s,179:211]=fields[s]
        full[s,211:215]=np.column_stack([v[s] for v in reaction])
    full.flush()
    del full
    (dest/"X.partial").replace(dest/"X.npy")
    for src in base.glob("*.npy"):
        if src.name!="X.npy" and not (dest/src.name).exists():
            os.link(src,dest/src.name)
    meta=json.loads((base/"manifest.json").read_text())
    meta["foreign_publication_delay"]=receipt
    for tag in ("all","nonmetal"):
        meta["expected_reaction"][tag]["coefficients"]=receipt["beta"][tag]
        meta["expected_reaction"][tag]["train_rows"]=receipt["fit_rows"]
    (RESULT/"delayedfeed_manifest.json").write_text(json.dumps(receipt,indent=2))
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2))
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    until=datetime.fromisoformat(p.parse_args().until)
    import psutil
    while datetime.now(timezone.utc)<until and (not (RESULT/"paperhistory_seed31_oneway0.225/metrics.csv").is_file()
              or psutil.virtual_memory().available/2**30<5.0):
        time.sleep(45)
    if (until-datetime.now(timezone.utc)).total_seconds()>1800:
        cache=create()
        fit_one(cache,31,.225,prefix="delayedfeed")
        from .legacy_turnover import run
        from .legacy_native_margin import run as native
        key="delayedfeed_seed31_oneway0.225"
        run(31,.225,[.225,.25],until,source_key=key)
        depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
        if depth.is_file():
            native(31,.225,until,depth_path=depth,tag="all_daily_clock",source_key=key,account_mode="daily_clock")
