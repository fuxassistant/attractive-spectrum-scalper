"""Reprice delayed, cancellable entries on the unchanged mechanical sunset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/"gc_renko100_20261123/data"))
import build as archive
NS=10**9
DELAY=NS//10


def day(args,cat):
    date,g=args
    low,high=archive.session_hours.session_bounds_ns(date)
    out=[]
    for utc,region in g.groupby("utc_date"):
        tab=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                         filters=[("available_ns",">=",low),("available_ns","<",high)])
        q={c:tab[c].to_numpy() for c in archive.QCOL}
        take=np.r_[np.diff(q["available_ns"])!=0,True]
        q={c:a[take] for c,a in q.items()}
        segments={q["available_ns"][a]:(a,b) for a,b in archive.runs(q)}
        for opening,rows in region.groupby("segment_start"):
            a,b=segments[opening]
            t=q["available_ns"][a:b];bid=q["bid_nano"][a:b]/NS;ask=q["ask_nano"][a:b]/NS
            for p in rows.itertuples():
                rec={"origin_id":p.origin_id}
                deadline=p.entry_ns+900*NS
                flip=p.flip_ns if p.flip_ns>=0 else np.iinfo(np.int64).max
                for delay in [0,10,30]:
                    check=p.signal_ns+delay*NS
                    entry=check+DELAY
                    trigger=min(flip,deadline)
                    last=max(entry,trigger)+DELAY
                    cancel=bool(delay and flip<=check)
                    x=y=np.nan; trade=np.nan;exit_ns=-1
                    if cancel:
                        # Cancellation is known at an actual physical flip even if the
                        # quote stream subsequently ends before the scheduled check.
                        x=y=0.;trade=0.;exit_ns=flip
                    elif entry<=t[-1]:
                        trade=1.
                        if last<=t[-1]:
                            start,stop=t.searchsorted([entry,last],"right")-1
                            lo=bid[stop]-ask[start];sh=bid[start]-ask[stop]
                            x,y=(lo,sh) if p.side==1 else (sh,lo)
                            exit_ns=last
                    rec.update({f"follow{delay}":x,f"invert{delay}":y,
                                f"entered{delay}":trade,f"end{delay}":exit_ns})
                out.append(rec)
    return out


def main():
    p=pd.read_parquet(LAB/"gc_break_risk_20261124/data/paths.parquet")
    cat=archive.replay.source_catalog()
    values=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,d in enumerate(pool.map(lambda g:day(g,cat),p.groupby("date"))):
            values+=d
            if i%75==0:print(i+1,len(values),flush=True)
    z=pd.DataFrame(values).sort_values("origin_id")
    ref=p.set_index("origin_id").loc[z.origin_id]
    np.testing.assert_allclose(z.follow0,ref.net_base,atol=1e-7,equal_nan=True)
    np.testing.assert_array_equal(z.end0,ref.exit_base_ns)
    assert z.origin_id.is_unique and len(z)==len(p)
    for s in [10,30]:
        assert z.loc[z[f"entered{s}"].eq(0),f"follow{s}"].eq(0).all()
    temp=HERE/"outcomes.tmp.parquet"
    z.to_parquet(temp,index=False);temp.replace(HERE/"outcomes.parquet")
    print("complete",len(z),flush=True)


if __name__=="__main__":main()
