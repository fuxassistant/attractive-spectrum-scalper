"""Save the same chronological 2022-24 model updates for paired policy replays."""
import argparse
import json
import shutil

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream
from .legacy_early import recalibrate


def export():
    import torch
    data=upstream()
    from poi_strategy.config import Config
    from poi_strategy.pipeline import week_windows
    from poi_strategy.learner import ActionValue,fit
    tag="early2022_seed31_oneway0.225"
    cfg=Config(train_end="2022-01-03T00:00:00Z",seed=31,cost_per_fill_oz=.225)
    cutoff=pd.Timestamp(cfg.train_end).value//1000000
    end=pd.Timestamp("2024-12-30",tz="UTC").value//1000000
    recalibrate(data,cutoff)
    out,src=RESULT/tag,SCRATCH/tag
    src.mkdir(exist_ok=True)
    shutil.copy2(out/"normalizer.json",src/"normalizer.json")
    norm=json.loads((out/"normalizer.json").read_text())
    names=data.manifest["feature_names"]
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device)
    model.load_state_dict(torch.load(out/"initial.pt",weights_only=True,map_location=device))
    for i,(start,stop) in enumerate(week_windows(cfg.train_end,end-1)):
        tag_date=pd.Timestamp(start,unit="ms",tz="UTC").strftime("%Y-%m-%d")
        folder=src/"weeks"/tag_date
        folder.mkdir(parents=True,exist_ok=True)
        weights=folder/"adaptive.pt"
        if weights.exists():
            model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        else:
            if i:
                eligible=data.train_indices(start)
                boundary=start-cfg.replay_history_weeks*7*86400000
                old=eligible[data.time[eligible]<boundary]
                ids=np.unique(np.r_[eligible[data.time[eligible]>=boundary],
                    np.random.default_rng(cfg.seed+i).choice(old,min(len(old),cfg.rehearsal_rows),replace=False)])
                fit(model,data,ids,cfg,cfg.weekly_iterations,start,lambda *a,**b:None,"weekly")
            temporary=folder/"weights.partial"
            torch.save(model.state_dict(),temporary)
            temporary.replace(weights)
        decisions=folder/"enriched_adaptive_decisions.parquet"
        if not decisions.exists():
            mask=(data.time>=start)&(data.time<stop)&data.train_candidate&data.valid
            pd.DataFrame(dict(available_ms=data.time[mask])).to_parquet(decisions,index=False)
        if i%20==0:
            print("early weekly receipts",i+1,flush=True)
    from .legacy_account_coordinate import run
    run(tag)


if __name__=="__main__":
    export()
