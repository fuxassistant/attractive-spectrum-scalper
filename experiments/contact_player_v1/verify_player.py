"""Compare the one-slot point-of-use policy with all frozen forward accounts."""
import json
import numpy as np
import pandas as pd
from . import tape
from .play import load_policy,replay
from experiments.landmark_rules_v1 import context,engine

def run():
    out=tape.OUT
    rows=pd.read_parquet(out/"policy_book.parquet").query("date>'2026-08-28'")
    targets=pd.read_parquet(out/"target_room.parquet").set_index(["anchor_ns","gate","ratio"],verify_integrity=True)
    count=0
    for path in tape.day_paths():
        part=rows[rows.date==path.name]
        if part.empty:continue
        day=context.load_day(path.resolve())
        for name in ("selected","rich_active"):
            policy=load_policy(name)
            for r in part[part.policy.eq(name)].itertuples():
                origin=r.anchor_ns-engine.SECOND
                for ratio in ([None,0,.5,1.] if name=="rich_active" else [None]):
                    result=replay(day,origin,policy,ratio)
                    net=result["net"]
                    expected=r.cash
                    sent=r.order
                    if ratio is not None and r.order:
                        arm=targets.loc[r.anchor_ns,r.action,ratio]
                        expected=arm.net
                        sent=arm.sent
                    assert np.isclose(np.nan if net is None else net,expected,equal_nan=True)
                    assert result["order"]==sent
                    count+=1
    (out/"player_replay_qa.json").write_text(json.dumps(dict(checks=count,passed=True),indent=2))
    print(count,"matched traces")
if __name__=="__main__":run()
