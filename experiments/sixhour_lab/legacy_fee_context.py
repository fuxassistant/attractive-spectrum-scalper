"""Train the continuation learner at several realistic costs and supply the assumed cost at decision time."""
import argparse
import hashlib
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from .legacy import SCRATCH,RESULT
from .legacy_gc import upstream


def prepare():
    ref=SCRATCH/"delayedfeed/cache"
    target=SCRATCH/"feecontext/cache"
    target.mkdir(parents=True,exist_ok=True)
    if (target/"manifest.json").is_file():
        return target
    meta=json.loads((ref/"manifest.json").read_text())
    old=np.load(ref/"X.npy",mmap_mode="r")
    partial=target/"X.partial"
    new=np.lib.format.open_memmap(partial,"w+",dtype=np.float32,shape=(len(old),216))
    for left in range(0,len(old),32768):
        ix=slice(left,left+32768)
        new[ix,:215]=old[ix]
        new[ix,215]=0.
    new.flush()
    del new
    partial.replace(target/"X.npy")
    for p in ref.glob("*.npy"):
        if p.name!="X.npy" and not (target/p.name).exists():
            os.link(p,target/p.name)
    meta["feature_names"].append("expected_one_way_cost_level")
    meta["features"]=216
    meta["groups"]["assumed_execution_cost"]=[215,216]
    recipe=dict(source="past-only delayed foreign releases and corrected current day return",
        costs_per_side=[.20,.225,.25],value_in_cache=0,coordinate="(one-way cost - .225)/.025",
        receipt="Assigned before comparing all actions at the state, held constant in the target transition",
        uniform=True,training_market_path_unchanged=True,train_rng_separate_from_equity_and_minibatch_order=True,
        source_sha256=hashlib.sha256((ref/"manifest.json").read_bytes()).hexdigest(),
        loss_sha256=hashlib.sha256(Path(__file__).with_name("legacy_cautious.py").read_bytes()).hexdigest())
    meta["fee_context"]=recipe
    (RESULT/"feecontext_manifest.json").write_text(json.dumps(recipe,indent=2))
    (target/"manifest.json").write_text(json.dumps(meta,indent=2))
    return target


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--until",required=True)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--capacity-control",action="store_true")
    a=p.parse_args()
    due=datetime.fromisoformat(a.until)
    target=prepare()
    if not a.prepare:
        upstream("feecontext_seed31_oneway0.225")
        from poi_strategy import pipeline
        from poi_strategy.learner import fit as initial
        from .legacy_cautious import fit
        from .legacy_corrected import fit_one
        from .legacy_turnover import run as switches
        from .legacy_native_margin import run as native
        family="feecapcontrol" if a.capacity_control else "feecontext"
        if a.capacity_control:
            ctrl=dict(cost_feature="constant zero, same 216-field architecture",training_per_side=.225,
                      source="identical feecontext cache")
            (RESULT/"feecapcontrol_manifest.json").write_text(json.dumps(ctrl,indent=2))
        else:
            pipeline.fit=lambda *args:initial(*args) if args[-1]=="core" else fit(*args,extra=0.,fee_context=True)
        fit_one(target,a.seed,.225,prefix=family)
        key=f"{family}_seed{a.seed}_oneway0.225"
        if datetime.now(timezone.utc)<due:
            switches(a.seed,.225,[.225,.25],due,source_key=key)
            depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
            native(a.seed,.225,due,depth_path=depth,tag="all_spell_clock",source_key=key,account_mode="spell_clock")
