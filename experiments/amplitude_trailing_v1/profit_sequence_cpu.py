"""Sequential companion jobs for the single spare CPU thread; March/April outcomes are never opened."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

from .profit_sequence_data import DEST,save_json


def main():
    while len(list((DEST/"weak_power").glob("*.json")))<72:
        time.sleep(15)
    parent=DEST/"protocol_rehearsal"
    selection=parent/"choice_v2"
    selection.mkdir(parents=True,exist_ok=True)
    cfg=dict(arch="summary",mode="joint",seconds=60,seed=171,hidden=32,epochs=30,patience=5,
        lr=.0012,batch=192,subset=1,shuffle_order=False,shuffle_labels=False,criterion="direct",objective="usd_binary")
    role="model_binary"
    save_json(selection/"model_selection.json",dict(roles=dict(hard="HARD",tight="TIGHT",fixed_train="FIXED_TRAIN",selected=role,adaptive=role,binary=role),
        selected_configs={k:dict(configs=[cfg],kind="binary",rule="guard") for k in ["selected","adaptive","binary"]}))
    prefix=[sys.executable,"-m"]
    package="experiments.amplitude_trailing_v1.profit_sequence_"
    jobs=[
        ("response",[package+"response"]),
        ("rehearsal",[package+"final","freeze","score","portfolio","--rehearse","--device","cpu","--replicates","9",
            "--selection",str(selection),"--output",str(parent/"february_execution_v2")]),
        ("transfer",[package+"transfer","train","--device","cpu","--methods","executable_clock","nearest_geometry","unique_gate"]),
    ]
    for name,cmd in jobs:
        done=parent/("cpu_completed_"+name+".json")
        if done.exists():
            continue
        start=time.time()
        print("begin",name,flush=True)
        subprocess.run(prefix+cmd,check=True)
        save_json(done,dict(command=cmd,seconds=time.time()-start,finished_unix=time.time()))


def integrated_rehearsal():
    """Exercise the current seven-arm feasibility, bounded grade forecasts and independent replay before final Y."""
    from . import profit_sequence_final as F
    from . import profit_sequence_replay as R
    from . import profit_sequence_train as T
    from . import profit_sequence_model as M
    from types import SimpleNamespace
    import torch
    parent=DEST/"protocol_rehearsal"
    selection=parent/"choice_v3"
    selection.mkdir(parents=True,exist_ok=True)
    direct=dict(configs=[T.model_config("summary",mode="flow")],kind="direct",rule="net")
    binary=dict(configs=[T.model_config("summary",objective="usd_binary")],kind="binary",rule="guard")
    cfg=dict(roles=dict(hard="HARD",tight="TIGHT",fixed_train="FIXED_TRAIN",selected="direct_held",adaptive="direct_held",
        expert_base="direct_held",expert="direct_held",binary="binary_held",replicated="binary_held"),
        selected_configs={k:direct for k in ["selected","adaptive","expert_base","expert"]} | {k:binary for k in ["binary","replicated"]})
    save_json(selection/"model_selection.json",cfg)
    base=M.configure
    def cpu_one(seed,device):
        base(seed,device)
        torch.set_num_threads(1)
    M.configure=cpu_one
    opts=SimpleNamespace(root=DEST,selection=selection,output=parent/"february_execution_v3",device="cpu",rehearse=True,replicates=9)
    F.freeze(opts)
    R.audit(DEST,opts.output,"cpu")
    F.gate_results(opts)
    F.portfolio_results(opts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--integrated-rehearsal",action="store_true")
    if p.parse_args().integrated_rehearsal:integrated_rehearsal()
    else:main()
