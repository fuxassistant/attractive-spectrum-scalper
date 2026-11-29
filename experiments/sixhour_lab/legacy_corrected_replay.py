"""Paired economic checks for the one-column repaired experiment."""
import argparse
from datetime import datetime,timezone
import time
from .legacy import RESULT
from .legacy_gc import score
from .legacy_native_margin import run as native
from .legacy_turnover import run as turnover


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    args=p.parse_args()
    deadline=datetime.fromisoformat(args.until)
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    schedule=[(31,.225),(31,.1),(73,.225)]
    while datetime.now(timezone.utc)<deadline:
        pending=False
        for seed,fee in schedule:
            key=f"correctday_seed{seed}_oneway{fee:g}"
            if not (RESULT/key/"metrics.csv").is_file():
                pending=True
                continue
            score(key,fee,deadline)
            turnover(seed,fee,sorted({fee,.225,.25}),deadline,source_key=key)
            native(seed,fee,deadline,tag="flat_first",flat_first=True,source_key=key)
            if depth.is_file():
                native(seed,fee,deadline,depth_path=depth,tag="depth2",source_key=key)
            else:
                pending=True
        if not pending:
            break
        time.sleep(45)
