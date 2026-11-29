from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import joblib
from experiments.contact_player_v1.learn import OUT,MODES,choose_touch,choose_response,policy_cash


def replay(date,policy="rich_active",*,model_dir=OUT):
    """Replay a single historical contact date using the frozen two-stage actor and strict allowlists."""
    model_dir=Path(model_dir)
    receipt=json.loads((model_dir/"learner.json").read_text())
    model_path=model_dir/"actors.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=receipt["model_sha"]:
        raise ValueError("frozen actor hash mismatch")
    actors=joblib.load(model_path)
    if policy=="selected":
        policy=actors["winner"]
    data=pd.read_parquet(OUT/"opportunities.parquet",filters=[("date","=",date)])
    if not len(data):
        raise ValueError("no contact records for requested date")
    if policy=="WAIT":
        action=np.full(len(data),"skip")
        accept=np.zeros(len(data),bool)
    else:
        tag,mode=policy.rsplit("_",1)
        if tag not in actors["actors"] or mode not in MODES:
            raise ValueError("unknown actor")
        actor=actors["actors"][tag]
        action,_,_=choose_touch(actor,data[actor["now"]["cols"]],mode)
        reached=(action=="wait")&data.wait_state.eq("confirmed")
        accept=np.zeros(len(data),bool)
        accept[reached],_=choose_response(actor,data.loc[reached,actor["response"]["cols"]],mode)
    pf=policy_cash(data,action,accept)
    return pd.DataFrame(dict(anchor_ns=data.anchor_ns.to_numpy(),first_action=action,enters_on_confirm=accept,**pf))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("date")
    p.add_argument("--policy",default="selected")
    a=p.parse_args()
    print(replay(a.date,a.policy).to_string(index=False))
