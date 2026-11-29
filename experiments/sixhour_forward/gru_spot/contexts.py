"""Expose the saved weekly encoder, source clock, and native spot state at that clock."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import SCRATCH
from experiments.sixhour_lab.legacy_gc import upstream
from .market import DEST,commands


BOOK_FIELDS=["decision_segment","fill_segment","decision_one_bid","decision_one_ask","fill_one_bid","fill_one_ask","two_bid",
             "two_ask","decision_bid","decision_ask"]


def model_source(cost,seed=31,source_dir=None,cache_dir=None):
    data=upstream()
    if cache_dir:
        from poi_strategy.cache import Dataset
        data=Dataset(Path(cache_dir),3)
    root=Path(source_dir) if source_dir else SCRATCH/f"seed{seed}_oneway{cost:g}"
    return root,data


def weekly_context(cost,seed=31,with_model=False,source_dir=None,cache_dir=None,training_encoder=False):
    run,data=model_source(cost,seed,source_dir,cache_dir)
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    torch.set_num_threads(1)
    use_training=bool(cache_dir) or training_encoder
    device="cuda" if use_training and torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high" if use_training else "highest")
    config=Config(**json.loads((run/"run_contract.json").read_text())["config"])
    assert abs(config.cost_per_fill_oz-cost)<1e-12
    norm=json.loads((run/"normalizer.json").read_text())
    fts=data.manifest["feature_names"]
    model=ActionValue(fts,range(len(fts)),data.manifest["ordered_visit_features"],
        np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    market=commands("enriched_adaptive",run).merge(pd.read_parquet(DEST/"schedule.parquet"),
        on=["day","week","available_ms"],validate="one_to_one")
    for week,g in market.groupby("week"):
        g=g.reset_index(names="calendar_index")
        ids=data.time.searchsorted(g.available_ms.to_numpy())
        np.testing.assert_array_equal(data.time[ids],g.available_ms)
        model.load_state_dict(torch.load(run/"weeks"/week/"adaptive.pt",map_location=device,weights_only=True))
        enc=embeddings(model,data,ids)
        head=head_arrays(model)
        bundle=(data,config,week,g,ids,enc,head)
        yield bundle+(model,) if with_model else bundle
