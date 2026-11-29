"""Compare numerical encoder backends against the preserved, ordered actions and values."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .contexts import model_source
from .market import DEST,commands


def run(source_dir,cache_dir):
    root,data=model_source(.225,source_dir=source_dir,cache_dir=cache_dir)
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    from poi_strategy.replay import run_replay
    cfg=Config(**json.loads((root/"run_contract.json").read_text())["config"])
    norm=json.loads((root/"normalizer.json").read_text())
    names=data.manifest["feature_names"]
    src=commands("enriched_adaptive",root)
    rec=[];mistakes=[]
    options=[("cpu","highest"),("cpu","high")]
    if torch.cuda.is_available():options.append(("cuda","high"))
    torch.set_num_threads(1)
    for dv,precision in options:
        torch.set_float32_matmul_precision(precision)
        model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],np.array(norm["mean"],np.float32),
            np.array(norm["std"],np.float32)).to(dv).eval()
        for week,block in src.groupby("week"):
            g=block.reset_index(drop=True);ids=data.time.searchsorted(g.available_ms.to_numpy())
            model.load_state_dict(torch.load(root/"weeks"/week/"adaptive.pt",map_location=dv,weights_only=True))
            e=embeddings(model,data,ids);head=head_arrays(model)
            for day,p in g.groupby("day"):
                ix=ids[p.index];start=p.equity_before.iloc[0]
                args=[np.asarray(x[ix]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,
                                                  data.phase,data.mechanical_side)]
                trace,eq,pos=run_replay(e[p.index],*args,*head,start,0,cfg.initial_equity,1.,cfg.cost_per_fill_oz,
                    cfg.max_leverage,cfg.minimum_equity,0)
                bad=trace[:,1]!=p.position.to_numpy()
                rec.append(dict(backend=dv,precision=precision,week=week,day=day,action_errors=bad.sum(),
                    delta=eq-start-p.net_delta.sum(),max_adv_error=np.max(np.abs(trace[:,6]-p.predicted_advantage.to_numpy()))))
                for i in np.flatnonzero(bad)[:3]:
                    mistakes.append(dict(backend=dv,precision=precision,day=day,available_ms=int(p.available_ms.iloc[i]),
                        expected=p.position.iloc[i],actual=trace[i,1],expected_adv=p.predicted_advantage.iloc[i],
                        actual_adv=trace[i,6],expected_before=p.equity_before.iloc[i],trace_before=trace[i,3]))
        print(dv,precision,pd.DataFrame(rec).query("backend==@dv and precision==@precision").action_errors.sum(),flush=True)
        del model
    folder=DEST/"hysteresis"/root.name
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rec).to_csv(folder/"encoder_parity.csv",index=False)
    pd.DataFrame(mistakes).to_csv(folder/"encoder_parity_examples.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("cache")
    a=p.parse_args();run(a.source,a.cache)
