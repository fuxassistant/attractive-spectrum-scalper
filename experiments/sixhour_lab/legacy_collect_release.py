"""Compare reading the previous external print at T with waiting for the completed foreign bar."""
import argparse
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run


def clock(mark_ms,order_ms):
    root=DEST/"delays"
    price=root/f"mark{mark_ms}_arrival{order_ms}.parquet"
    if price.exists():
        return price
    left=pd.read_parquet(root/f"{mark_ms}ms.parquet")
    right=pd.read_parquet(root/f"{order_ms}ms.parquet")
    assert np.array_equal(left.available_ms,right.available_ms)
    f=left[["day","symbol","available_ms"]].copy()
    for field in ("bid","ask","seg","bsize","asize"):
        f["dec_"+field]=left["fill_"+field]
        f["fill_"+field]=right["fill_"+field]
    f.to_parquet(price,index=False)
    return price


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    due=datetime.fromisoformat(p.parse_args().until)
    foreign=RESULT/"external_release_delay.parquet"
    while not foreign.exists() or not (DEST/"delays/1000ms.parquet").exists():
        if datetime.now(timezone.utc)>=due:
            raise SystemExit(0)
        time.sleep(20)
    for key in ("seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225"):
        for name,t1,t2,miss in (("archive",0,100,False),("previous",0,100,True),
                                ("collect100",100,350,False),("collect350",350,1000,False)):
            run(31,.225,due,tag="release_"+name,flat_first=True,market_file=clock(t1,t2),
                source_key=key,account_mode="daily_clock",foreign_file=foreign if miss else None)
