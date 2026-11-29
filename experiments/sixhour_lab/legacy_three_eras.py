"""A third chronological origin and an earlier seed replication with the fixed realistic-cost contract."""
import argparse
from datetime import datetime, timezone
import pandas as pd

from .legacy_gc import upstream
from .legacy_early import recalibrate, study


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--origin",choices=["2019","2022"],required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--until",required=True)
    args=p.parse_args()
    start,end={"2019":("2019-01-07","2022-01-03"),"2022":("2022-01-03","2024-12-30")}[args.origin]
    family="delayedfeed"
    due=datetime.fromisoformat(args.until)
    if datetime.now(timezone.utc)<due:
        data=upstream(family+"_seed31_oneway0.225")
        recalibrate(data,pd.Timestamp(start,tz="UTC").value//1000000,family)
        study(data,.225,args.seed,due,prefix="early"+args.origin+"_"+family,origin=start,last=end)
