"""From-scratch clock-matched replication on another seed and two independent earlier WFV fits."""
import argparse
from datetime import datetime,timezone
import time

import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["early","later"])
    p.add_argument("--until",required=True)
    args=p.parse_args()
    due=datetime.fromisoformat(args.until)
    if args.mode=="early":
        from .legacy_early import recalibrate,study
        for family in ("delayedfeed","correctday"):
            if (due-datetime.now(timezone.utc)).total_seconds()<1800:
                break
            data=upstream(family+"_seed31_oneway0.225")
            recalibrate(data,pd.Timestamp("2022-01-03",tz="UTC").value//1000000,family)
            study(data,.225,31,due,prefix="early2022_"+family)
            del data
    else:
        from .legacy_corrected import fit_one
        from .legacy_native_input import evaluate
        from .legacy_native_margin import run as native
        from .legacy_turnover import run as switches
        depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
        for seed in (31,73):
            data=upstream("delayedfeed_seed31_oneway0.225")
            if seed==73:
                fit_one(SCRATCH/"delayedfeed/cache",seed,.225,prefix="delayedfeed")
            key=f"delayedfeed_seed{seed}_oneway0.225"
            switches(seed,.225,[.225,.25],due,source_key=key)
            for mode in ("daily_clock","spell_clock"):
                native(seed,.225,due,depth_path=depth,tag="all_"+mode,source_key=key,account_mode=mode)
            evaluate(key)
