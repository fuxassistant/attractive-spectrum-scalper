"""Two-sided selected entries with actual 100-ms trigger liquidation in the native quote segment."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"allocation"))
from session_rule import data

old_path=RUN.parent/"gc_break_risk_20261124/protection/native.py"
spec=importlib.util.spec_from_file_location("historical_stops",old_path)
historical=importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)
NS=historical.NS


def day(pair,catalog):
    date,group=pair
    low,high=historical.archive.session_hours.session_bounds_ns(date)
    rows=[]
    for utc,batch in group.groupby("utc_date"):
        tab=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=historical.archive.QCOL,
                          filters=[("available_ns",">=",low),("available_ns","<",high)])
        src={c:tab[c].to_numpy() for c in historical.archive.QCOL}
        keep=np.r_[np.diff(src["available_ns"])!=0,True]
        src={c:v[keep] for c,v in src.items()}
        runs={src["available_ns"][a]:(a,b) for a,b in historical.archive.runs(src)}
        for start,g in batch.groupby("segment_start"):
            a,b=runs[start]
            args=[src[c][a:b] for c in ("available_ns","bid_nano","ask_nano")]
            for p in g.itertuples():
                cash,end,peak,adverse=historical.replay(*args,p.entry_ns,p.exit_ns,p.side*p.act,int(round(p.target*NS)))
                if p.target==0:
                    cash[-1],end[-1]=cash[0],end[0]
                rows.append([p.origin_id,p.target,peak,adverse,*cash,*end])
    return rows


def main():
    d=data()
    ref=pd.read_parquet(RUN.parent/"gc_session_trend_20261124/data/opportunities.parquet",
                        columns=["origin_id","segment_start","x_nearest_hist_ahead","x_nearest_hist_behind"])
    d=d.merge(ref,on="origin_id",validate="one_to_one")
    level=np.where(d.act==1,d.x_nearest_hist_ahead,d.x_nearest_hist_behind)*d.scale
    vwap=-d.act*d.o_day_vwap_dist*d.scale
    dist=np.stack([level,vwap],axis=1)
    dist[~np.isfinite(dist)|(dist<2)|(dist>8)]=np.inf
    nearest=dist.min(axis=1)
    d["target"]=np.where(np.isfinite(nearest),d.mid+d.act*d.side*nearest,0.)
    rows=[]
    catalog=historical.archive.replay.source_catalog()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for block in pool.map(lambda pair:day(pair,catalog),d.groupby("date")):
            rows.extend(block)
    arms=historical.ARMS
    out=pd.DataFrame(rows,columns=["origin_id","target","peak","adverse",*["cash_"+s for s in arms],*["exit_"+s for s in arms]])
    ref=d.set_index("origin_id").loc[out.origin_id]
    assert len(out)==2500 and out.origin_id.is_unique
    np.testing.assert_allclose(out.cash_base,ref.forward,equal_nan=True,atol=1e-6)
    np.testing.assert_array_equal(out.exit_base,ref.exit_ns)
    for arm in arms[1:]:
        known=out.exit_base.ge(0)&out["exit_"+arm].ge(0)
        assert (out.loc[known,"exit_"+arm]<=out.loc[known,"exit_base"]).all()
    out.to_parquet(HERE/"native_actions.parquet",index=False)
    print("published",len(out),"two-sided native paths",flush=True)


if __name__=="__main__":main()
