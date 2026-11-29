"""Apply one previously specified switching rule to additional initializations, including native depth."""
import argparse
from datetime import datetime, timezone
import time

from .legacy import RESULT
from .legacy_turnover import run as switches
from .legacy_native_margin import run as native
from .legacy_release_clock import run as clock


def run(due):
    import pandas as pd
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    remaining=[(seed,cost) for seed in (73,151) for cost in (.1,.225)]
    while remaining and datetime.now(timezone.utc)<due:
        ready=[(s,c) for s,c in remaining if (RESULT/f"seed{s}_oneway{c:g}"/"metrics.csv").is_file()]
        if not ready:
            time.sleep(45)
            continue
        for seed,cost in ready:
            key=f"seed{seed}_oneway{cost:g}"
            switches(seed,cost,sorted({cost,.225,.25}),due)
            clock(key,pd.read_parquet(RESULT/"external_release_delay.parquet"))
            if depth.exists() and (seed,cost)!=(73,.225):
                for tag in ("daily_clock","spell_clock"):
                    native(seed,cost,due,depth_path=depth,tag="all_"+tag,account_mode=tag)
            print(key,"independent replay complete",flush=True)
            remaining.remove((seed,cost))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    run(datetime.fromisoformat(p.parse_args().until))
