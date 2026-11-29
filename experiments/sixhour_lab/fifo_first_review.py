"""Wait for the market's observed reaction to the first limit fill before making a single liquidation decision."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .fifo_first_fill import ROOT, OUT, tape, observe, forecasts, evaluate


def sample(path):
    rows=pd.read_parquet(path).query("stage=='touch' and horizon=='landmark'")
    if rows.empty:
        return pd.DataFrame()
    data=tape(rows.day.iloc[0])
    views=[]
    for delay in (3,30,120):
        records=[observe(data,row,delay*10**9) for row in rows.itertuples()]
        views.append(rows.join(pd.DataFrame(records,index=rows.index)).assign(delay=delay))
    return pd.concat(views,ignore_index=True)


def run():
    files=sorted((ROOT/"sixhour_sequence/range_fifo_days").glob("*_pairs.parquet"))
    with ThreadPoolExecutor(3) as pool:
        views=pd.concat(pool.map(sample,files),ignore_index=True)
    tables=[]
    for delay, raw in views.groupby("delay"):
        folder=OUT/("wait_"+str(delay)+"s")
        folder.mkdir(parents=True,exist_ok=True)
        with threadpool_limits(limits=1):
            scored=forecasts(raw.copy())
        assert np.all(scored[scored.active].decision==scored[scored.active].entry+100_000_000+delay*10**9)
        scored.to_parquet(folder/"states.parquet",index=False)
        evaluate(scored,folder)
        tables.append(pd.read_csv(folder/"scores.csv").assign(wait_s=delay))
    tables.append(pd.read_csv(OUT/"scores.csv").assign(wait_s=0))
    pd.concat(tables,ignore_index=True).to_csv(OUT/"review_comparison.csv",index=False)


if __name__=="__main__":
    run()
