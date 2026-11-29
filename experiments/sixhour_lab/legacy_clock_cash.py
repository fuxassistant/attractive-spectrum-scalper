"""Distinguish a measured M3 cash outcome from continuously observed intrainterval risk."""
import argparse
from datetime import datetime,timezone
import time

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    due=datetime.fromisoformat(p.parse_args().until)
    base=RESULT.parents[1]/"sixhour_exit/legacy_depth"
    keys=["seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225","seed73_oneway0.225",
          "paperhistory_seed31_oneway0.225","paperstate_seed31_oneway0.225"]
    while datetime.now(timezone.utc)<due:
        outstanding=0
        for key in keys:
            if not (RESULT/key/"metrics.csv").exists():
                outstanding+=1
                continue
            for scope in ("late","all"):
                path=base/("schedule_depth_late.parquet" if scope=="late" else "schedule_depth.parquet")
                if not path.exists():
                    outstanding+=1
                    continue
                for mode in ("daily_clock","spell_clock"):
                    tag=f"{scope}_{mode}"
                    if not (DEST/key/(tag+"_scores.csv")).exists():
                        run(31,.225,due,depth_path=path,tag=tag,source_key=key,account_mode=mode)
        if not outstanding:
            break
        time.sleep(45)
