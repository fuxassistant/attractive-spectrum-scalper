"""Two-lot book replay and a distinct policy which has to exit before re-entry."""
import argparse
from datetime import datetime, timezone
import time

import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run


def process(mode, until):
    if mode == "flat":
        for seed in (31,73):
            for fee in (.1,.225):
                run(seed, fee, until, tag="flat_first", flat_first=True)
        return
    base=RESULT.parents[1]/"sixhour_exit/legacy_depth"
    complete=base/"schedule_depth.parquet"
    early=DEST/"depth_late.parquet"
    dates=pd.read_parquet(DEST/"schedule.parquet",columns=["day"]).day.unique()
    late=sorted(d for d in dates if d>="2026-06-01")
    while datetime.now(timezone.utc)<until:
        if complete.is_file():
            for seed in (31,73):
                for fee in (.1,.225):
                    run(seed,fee,until,depth_path=complete,tag="depth2")
            return
        paths=[base/"days"/(day+".parquet") for day in late]
        if not early.exists() and all(p.is_file() for p in paths):
            pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True).to_parquet(early,index=False)
        if early.exists():
            for fee in (.1,.225):
                run(31,fee,until,depth_path=early,tag="depth2_late")
        time.sleep(30)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["flat","book"])
    p.add_argument("--until",required=True)
    a=p.parse_args()
    process(a.mode,datetime.fromisoformat(a.until))
