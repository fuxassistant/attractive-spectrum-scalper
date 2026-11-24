"""Causal effort histories on 24 physical Renko publications, ending at decision."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from teacher import archive, LAB, HERE, NS
from spectrum.features.renko import build_bricks


LENGTH=24
FIELDS=["side_direction","log_seconds","batch_log","side_progress_re","log_actual_path_usd",
        "log_volume","log_contracts_per_dollar","side_flow","side_early_flow","side_late_flow",
        "late_volume_share","side_early_progress_re","side_late_progress_re","observed"]
DIRECTIONAL=[0,3,7,8,9,11,12]


def packet_features(t,mid,tt,qty,side,scale,zero):
    align=np.flatnonzero((mid-zero)%(int(scale)*NS)==0)
    if not len(align): raise ValueError("missing day anchor")
    start=align[0]
    df=build_bricks(t[start:],mid[start:],tt,qty,side,step_nano=int(scale)*NS)
    df=df.loc[df.complete].copy()
    progress=df.progress_ticks*.1
    cost=df.volume.div(progress.abs().where(progress.ne(0)))
    raw=np.stack([df.direction,np.log1p(df.duration_s),np.log1p(df.batch_size),progress/scale,
        np.log1p(df.path_ticks*.1),np.log1p(df.volume),np.log1p(cost),df.imbalance,df.early_imbalance,
        df.late_imbalance,df.late_volume.div(df.volume.where(df.volume.gt(0))),
        df.early_progress_ticks*.1/scale,df.late_progress_ticks*.1/scale,
        np.ones(len(df))],axis=1).astype("float32")
    return df.end_ns.to_numpy(),raw


def one_day(chunk,catalog,session):
    day,rows=chunk
    low,high=archive.session_hours.session_bounds_ns(day)
    records=[]
    for utc,group in rows.groupby("utc_date"):
        rec=catalog[utc][0]
        table=pq.read_table(Path(rec["market"])/"quotes.parquet",columns=archive.QCOL,
                   filters=[("available_ns",">=",low),("available_ns","<",high)])
        source={c:table[c].to_numpy() for c in archive.QCOL}
        unique=np.r_[np.diff(source["available_ns"])!=0,True]
        source={c:v[unique] for c,v in source.items()}
        trades=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),
            columns=["ts_recv","size","side"],filters=[("ts_recv",">=",low),("ts_recv","<",high)])
        tt,qty,ag=[trades[c].to_numpy() for c in ["ts_recv","size","side"]]
        ag=np.select([ag==66,ag==65],[1,-1],0)
        blocks={source["available_ns"][l]:(l,r) for l,r in archive.runs(source)}
        for (first,scale),g in group.groupby(["segment_start","scale"]):
            l,r=blocks[first]
            t=source["available_ns"][l:r]
            midpoint=(source["bid_nano"][l:r]+source["ask_nano"][l:r])//2
            trim=np.r_[True,np.diff(midpoint)!=0]
            trim[-1]=True
            origin=session.loc[(day,g.symbol.iloc[0]),"zero"]
            bseq,features=packet_features(t[trim],midpoint[trim],tt,qty,ag,scale,int(origin))
            for row in g.itertuples():
                end=bseq.searchsorted(row.signal_ns)
                assert end<len(bseq) and bseq[end]==row.signal_ns
                start=max(0,end-LENGTH+1)
                seq=np.full((LENGTH,len(FIELDS)),np.nan,np.float32)
                seq[:,-1]=0
                seq[-(end-start+1):]=features[start:end+1]
                seq[:,DIRECTIONAL]*=row.side
                assert seq[-1,0]==1 and np.isclose(seq[-1,2],np.log1p(row.x_batch))
                records.append((row.origin_id,seq,(row.signal_ns-bseq[start])/NS,bseq[start],bseq[end]))
    return records


def main():
    old=LAB/"gc_session_trend_20261124/data"
    o=pd.read_parquet(old/"opportunities.parquet")
    rows=o[o.fixed_slot].sort_values(["signal_ns","origin_id"])
    sessions=pd.read_csv(old/"sessions.csv").set_index(["date","symbol"])
    catalog=archive.replay.source_catalog()
    results={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,group in enumerate(pool.map(lambda g:one_day(g,catalog,sessions),rows.groupby("date"))):
            results.update({r[0]:r[1:] for r in group})
            if i%50==0: print(i+1,len(results),flush=True)
    order=rows.origin_id.to_numpy()
    assert len(results)==len(order)
    arr=np.stack([results[k][0] for k in order])
    span=np.asarray([results[k][1] for k in order])
    end=np.asarray([results[k][3] for k in order],dtype=np.int64)
    np.testing.assert_array_equal(end,rows.signal_ns)
    tmp=HERE/"bricks.tmp.npz"
    np.savez_compressed(tmp,seq=arr,origin_id=order,elapsed_seconds=span)
    tmp.replace(HERE/"bricks.npz")
    receipt=dict(n=len(rows),channels=FIELDS,native_end_equal_signal=True,
        complete_24=float((arr[:,:,-1].sum(axis=1)==24).mean()),
        seconds_spanned_quantiles=np.quantile(span,[.1,.5,.9]).tolist())
    (HERE/"brick_verification.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__": main()
