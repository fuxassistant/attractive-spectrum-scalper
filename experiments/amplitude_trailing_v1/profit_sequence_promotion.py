"""Once-only predeclared extra initialization check for the last pre-March global candidate."""
import argparse
import json
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_hurdle as H
from . import profit_sequence_binary as B
from .profit_sequence_data import DEST,SOURCE,save_json
from experiments.amplitude_oracle_v1.run import sha256


def run(root,selection):
    out=root/"late_replication"
    out.mkdir(exist_ok=True)
    receipt=out/"registered_family.json"
    sr=selection/"model_selection.json"
    result=json.loads(sr.read_text())
    spec=result["selected_configs"]["adaptive"]
    previous=list(spec["vote_seeds"])
    extra=[s for s in [719,1381,3457,4721,8303] if s not in previous][:max(0,3-len(previous))]
    identity=dict(source_selection_sha=sha256(sr),candidate=result["roles"]["adaptive"],kind=spec["kind"],
        configuration=spec["configs"][0],previous=previous,replicate=extra,
        rationale="Only this predeclared single family may be promoted. No recursive promotion after learning the result.")
    if receipt.exists() and json.loads(receipt.read_text())!=identity:
        raise ValueError("Late replication cannot switch family")
    save_json(receipt,identity)
    if extra:
        dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
        meta,seq=M.read_x(dates,root)
        raw=M.read_raw(meta)
        y,known=M.targets(raw,meta.risk.to_numpy())
        data=H.warped_paths(seq,spec["configs"][0]["clock"]) if spec["kind"]=="hurdle" else seq
        for seed in extra:
            cfg=dict(spec["configs"][0],seed=seed)
            for f in T.FOLDS:
                if spec["kind"]=="hurdle":H.train_trial(meta,data,y,raw,known,cfg,f,root,"cuda")
                elif spec["kind"]=="binary":B.trial(meta,data,raw,y,known,cfg,f,root,"cuda")
                elif spec["kind"]=="direct":T.trial(meta,data,raw,y,known,cfg,f,root,"cuda")
                else:raise ValueError(spec["kind"])
    save_json(out/"complete.json",identity|{"extra_fold_fits":len(extra)*len(T.FOLDS)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--selection",type=Path,required=True)
    a=p.parse_args()
    run(a.root,a.selection)
