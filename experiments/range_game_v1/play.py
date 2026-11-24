"""Replay one UTC slot of the historical range player, including activation and contact choices."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from . import admission, manager, state
from .run import OUT,digest
from .audit import audit_slot
from .guarded import guard,DEST


def play(clock,active=False,original=False):
    ts=pd.Timestamp(clock,tz="UTC")
    if ts.second or ts.microsecond or ts.nanosecond:
        raise ValueError("Specify an exact UTC slot starting minute")
    eid=int(ts.timestamp()//60)
    slot=next((s for s in state.load_year(ts.year) if s["episode_id"]==eid),None)
    if slot is None:
        raise ValueError("Expected weekday 00:15, 02:15, ..., 18:15 UTC with supported archive")
    if original:
        receipt=json.loads((OUT/"freeze.json").read_text())
        files=[OUT/"admission_all.joblib",OUT/"manager_full.joblib"]

    else:
        guard(slot)
        receipt=json.loads((DEST/"freeze.json").read_text())
        files=[DEST/"admission.joblib",DEST/"manager.joblib"]
    assert all(digest(f)==receipt["sha"][f.name] for f in files)
    gate,policy=map(joblib.load,files)
    activations,starts=admission.decide([slot],gate,active=active)
    a,b=int(activations[0]),int(starts[0])
    replay=manager.replay(slot,b,policy)
    audit_slot(slot,b,replay)
    return dict(slot_utc=str(ts),mode="active" if active else "primary",geometry="original" if original else "guarded",
                activation_minute=a,first_entry_minute=b,net_usd_per_oz=None if replay["unknown"] else replay["net"],
                unresolved=bool(replay["unknown"]),end_reason=replay["end_reason"],end_minute=replay["end_t"],
                actions=replay["actions"],trades=replay["trades"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("utc_slot",help="Example: '2026-05-06 08:15'")
    parser.add_argument("--active",action="store_true")
    parser.add_argument("--original",action="store_true")
    args=parser.parse_args()
    print(json.dumps(play(args.utc_slot,args.active,args.original),ensure_ascii=False,indent=2,
                     default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))

