"""Count native BBO support for the subsecond decision and longer trade-feature windows."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .dataset import OUT,NS
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at


def per_day(item):
    day,g=item;raw,t,b,a,seg=tape(day);rows=[]
    for r in g.itertuples():
        i=index_at(raw,t,seg,r.signal);assert i>=0
        grid=r.signal-r.signal%NS
        j=index_at(raw,t,seg,grid)
        record={"id":r.id,"day":r.day,"split":r.split,"n":r.n,"have_renko":r.nr>0,"have_clock":r.nc>0,
                "same_grid_epoch":j>=0 and seg[j]==seg[i],"quote_age_ms":(r.signal-raw[raw.searchsorted(r.signal,"right")-1])/1e6}
        for seconds in [30,300,1800]:
            ix=index_at(raw,t,seg,r.signal-seconds*NS)
            record["same_"+str(seconds)+"s"]=ix>=0 and seg[ix]==seg[i]
        rows.append(record)
    return rows


def run():
    f=pd.read_parquet(OUT/"paths.parquet",columns=["id","day","split","n","signal","nr","nc"])
    with ThreadPoolExecutor(2) as pool:
        rows=[r for day in pool.map(per_day,f.groupby("day")) for r in day]
    what=pd.DataFrame(rows)
    what.to_parquet(OUT/"native_prefix_support.parquet",index=False)
    x=what.groupby(["split",what.n.eq(1)]).agg(rows=("id","size"),grid_continuous=("same_grid_epoch","sum"),
                  supported_30=("same_30s","sum"),supported_300=("same_300s","sum"),supported_1800=("same_1800s","sum"),
                  median_quote_age_ms=("quote_age_ms","median"))
    x.to_csv(OUT/"native_prefix_support.csv")
    print(x.to_string(),flush=True)


if __name__=="__main__":run()
