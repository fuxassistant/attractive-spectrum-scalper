"""Second real exit clock anchored to the held inverse position, verified against original follow."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from labels import archive, OLD, RUN, make, clock, NS


def day(item,catalog,sessions):
    date,group=item
    low,hi=archive.session_hours.session_bounds_ns(date)
    out=[]
    for utc,bank in group.groupby("utc_date"):
        tab=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                          filters=[("available_ns",">=",low),("available_ns","<",hi)],use_threads=False)
        src={c:tab[c].to_numpy() for c in tab.column_names}
        keep=np.r_[np.diff(src["available_ns"])!=0,True]
        src={k:v[keep] for k,v in src.items()}
        bounds={src["available_ns"][i]:(i,j) for i,j in archive.runs(src)}
        for start,g in bank.groupby("segment_start"):
            i,j=bounds[start];t,bid,ask=[src[k][i:j] for k in ("available_ns","bid_nano","ask_nano")]
            zero=int(sessions.loc[(date,g.symbol.iat[0]),"zero"])
            ticks,dirs=clock(t,(bid+ask)//2,zero,5.)
            real=make(g,t,bid,ask,ticks,dirs)
            np.testing.assert_array_equal(real["exit"],g.exit_5)
            np.testing.assert_allclose(real["follow"],g.follow_5,atol=1e-6,equal_nan=True)
            np.testing.assert_allclose(real["opp"],g.opp_5,atol=1e-6,equal_nan=True)
            flip=make(g.assign(side=-g.side),t,bid,ask,ticks,dirs)
            before=t.searchsorted(g.entry_ns.to_numpy(),"right")-1
            def close_quotes(stamps,values):
                idx=np.maximum(0,t.searchsorted(stamps,"right")-1)
                return np.where(stamps>=0,values[idx]/NS,np.nan)
            equal=(real["exit"]==flip["exit"])&(real["exit"]>=0)
            np.testing.assert_allclose(real["opp"][equal],flip["follow"][equal],atol=1e-8)
            # Direct lookup of the first published packet hostile to the new held side.
            check=np.unique(np.linspace(0,len(g)-1,min(len(g),5)).astype(int))
            for idx in check:
                r=g.iloc[idx]
                later=ticks[(ticks>r.signal_ns)&(dirs==r.side)]
                assert flip["reverse"][idx]==(later[0] if len(later) else -1)
            out.append(pd.DataFrame(dict(origin_id=g.origin_id.to_numpy(),exit_inv=flip["exit"],
                        inverse=flip["follow"],opposite_at_inv=flip["opp"],flip_inv=flip["reverse"],
                        entry_spread=(ask[before]-bid[before])/NS,
                        bid_at_follow=close_quotes(real["exit"],bid),ask_at_follow=close_quotes(real["exit"],ask),
                        bid_at_inverse=close_quotes(flip["exit"],bid),ask_at_inverse=close_quotes(flip["exit"],ask))))
    return out


def main():
    cols=["origin_id","date","utc_date","symbol","segment_start","signal_ns","entry_ns","side"]
    m=pd.read_parquet(RUN/"small_bricks/meta.parquet",columns=cols)
    h=pd.read_parquet(HERE.parent/"labels.parquet",columns=["origin_id","exit_5","follow_5","opp_5"])
    d=m.merge(h,on="origin_id",validate="one_to_one")
    c=archive.replay.source_catalog();sessions=pd.read_csv(OLD/"data/sessions.csv").set_index(["date","symbol"])
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as workers:
        for batch in workers.map(lambda x:day(x,c,sessions),d.groupby("date")):
            rows.extend(batch)
    z=pd.concat(rows,ignore_index=True).sort_values("origin_id").reset_index(drop=True)
    np.testing.assert_array_equal(m.origin_id,z.origin_id)
    tmp=HERE/"native_marks_writing.parquet"
    z.to_parquet(tmp,index=False)
    tmp.replace(HERE/"marks.parquet")
    print(dict(origins=len(z),known_inverse=int(z.inverse.count())),flush=True)


if __name__=="__main__":
    main()
