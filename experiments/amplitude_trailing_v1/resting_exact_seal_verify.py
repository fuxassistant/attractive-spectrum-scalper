"""Reconstruct both frozen order selections from action-time projections alone."""
import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .verify import _sha
from .build import write_json


OBSERVED = ["date", "origin_id", "side", "near", "inset", "ttl", "position", "width",
            "spread", "risk_unit", "cycles", "efficiency", "outside", "center_shift", "width_change"]


def projected_rows(src):
    physical = pd.concat([pd.read_parquet(p, columns=OBSERVED) for p in sorted((src/"days").glob("*.parquet"))],
                         ignore_index=True)
    width = physical.width
    physical["oriented_position"] = np.where(physical.side > 0, physical.position, 1.-physical.position)
    physical["cost_ratio"] = (physical.spread + .30)/width
    phase = (physical.origin_id % 86400)*(2.*np.pi/86400)
    physical["clock_sin"], physical["clock_cos"] = np.sin(phase), np.cos(phase)
    menu = list(itertools.product([True, False], [0.,.15], [15,60,120], ["active","rest"]))
    order = {key:i for i,key in enumerate(menu)}
    rows = []
    for standing, execution in enumerate(["active","rest"]):
        part = physical.assign(standing=standing)
        part["action"] = [order[w,off,life,execution] for w,off,life in zip(part.near,part.inset,part.ttl)]
        rows.append(part)
    full = pd.concat(rows,ignore_index=True).sort_values(["origin_id","action"]).reset_index(drop=True)
    actions = full.action.to_numpy().reshape(-1, len(menu))
    if not (actions==np.arange(len(menu))).all():
        raise ValueError("A scheduled choice has a missing or duplicate action")
    return full, menu


def verify(base, out):
    result = {}
    for version in (1,2):
        folder = base/f"resting_policy_v{version}"
        seal = json.loads((folder/"seal.json").read_text())
        frozen = json.loads((folder/"freeze.json").read_text())
        protocol = json.loads((folder/"protocol.json").read_text())
        if seal["decisions"]!=_sha(folder/"choices.parquet") or seal["freeze"]!=_sha(folder/"freeze.json"):
            raise ValueError("Frozen portfolio hash differs")
        full,menu = projected_rows(base/f"resting_eval_v{version}")
        choices = pd.read_parquet(folder/"choices.parquet")
        origin = full.iloc[::len(menu)][["date","origin_id"]].reset_index(drop=True)
        if not choices[["date","origin_id"]].equals(origin):
            raise ValueError("Projection calendar differs")
        if frozen["actions"]!=[list(row) for row in menu]:
            raise ValueError("Stored predictor action order differs")
        scores = {}
        for name in frozen["model"]:
            idx = int(name)
            path = folder/f"model_{idx}.joblib"
            if frozen["model"][name]!=_sha(path):raise ValueError("Frozen model differs")
            hurdle,reg = joblib.load(path)
            _,target,past = protocol["configs"][idx]
            features = seal["projection"] if past else seal["projection"][:10]
            x = full[features].fillna(-1000).to_numpy(dtype=np.float32)
            val = reg.predict(x)
            if target!="direct":val*=full.risk_unit.to_numpy()
            if hurdle is not None:val*=hurdle.predict_proba(x)[:,1]
            scores[idx] = np.round(val,7).reshape(len(origin),len(menu))
        decisions = {}
        for name,rule in frozen["roles"].items():
            value = scores[rule["trial"]]
            selected = np.where(value.max(axis=1)>rule["margin"],value.argmax(axis=1),-1)
            if name=="primary" and not frozen["enable"]:selected[:]=-1
            decisions[name] = selected
        decisions.update(fixed=frozen["fixed"],wait=-1,near60_active=menu.index((True,0.,60,"active")),
                         near60_rest=menu.index((True,0.,60,"rest")))
        for role,action in decisions.items():
            if not np.all(choices[role].to_numpy()==action):raise ValueError("Portfolio differs for "+role)
        result[str(version)] = dict(origins=len(origin),models=len(scores),predictions=len(full)*len(scores),
                                    checked_actions=len(decisions)*len(origin),seal=_sha(folder/"seal.json"))
    write_json(out/"causal_choices.json",dict(status="PASS",versions=result,columns_read=OBSERVED,source=_sha(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args();verify(args.base,args.out)
