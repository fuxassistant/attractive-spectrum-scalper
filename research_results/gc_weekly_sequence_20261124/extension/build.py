"""Causal open-position state at original exit trigger, same-entry executable extension labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"path"))
from teacher import archive,LAB,NS
LAT=NS//10
TERMS=[0,30,180,600]


def state_at(t,bid,ask,trades,entry,trigger,side,vwap):
    i,j=t.searchsorted([entry,trigger],"right")-1
    mid=(bid[j]+ask[j])/2
    first=(bid[i]+ask[i])/2
    entry_px=ask[i] if side==1 else bid[i]
    exit_px=bid if side==1 else ask
    marks=side*(exit_px[i:j+1]-entry_px)
    middle=i+max(0,t[i:j+1].searchsorted(entry+(trigger-entry)//2,"right")-1)
    delta=side*(mid-first)
    tt,volume,flow=trades
    l,h,r=tt.searchsorted([entry,entry+(trigger-entry)//2,trigger],"right")
    qty=volume[r]-volume[l]
    early=volume[h]-volume[l]
    late=volume[r]-volume[h]
    return dict(elapsed=np.log1p((trigger-entry)/NS),spread=ask[j]-bid[j],
        mark=marks[-1],mfe=marks.max(),mae=marks.min(),giveback=marks.max()-marks[-1],
        recovery=marks[-1]-marks.min(),late_change=side*(exit_px[j]-exit_px[middle]),
        day_vwap_distance=side*(mid-vwap),log_volume=np.log1p(qty),
        log_effort=np.log1p(qty/abs(delta)) if abs(delta)>1e-8 else np.nan,
        flow=side*(flow[r]-flow[l])/qty if qty else np.nan,
        early_flow=side*(flow[h]-flow[l])/early if early else np.nan,
        late_flow=side*(flow[r]-flow[h])/late if late else np.nan,
        late_volume_share=late/qty if qty else np.nan)


def day(item,cat,qa=False):
    date,group=item
    low,high=archive.session_hours.session_bounds_ns(date)
    result=[]
    for utc,region in group.groupby("utc_date"):
        table=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
            filters=[("available_ns",">=",low),("available_ns","<",high)])
        src={k:table[k].to_numpy() for k in archive.QCOL}
        take=np.r_[np.diff(src["available_ns"])!=0,True]
        src={k:v[take] for k,v in src.items()}
        tr=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","side"],
            filters=[("ts_recv",">=",low),("ts_recv","<",high)])
        tt=tr["ts_recv"].to_numpy(); qty=tr["size"].to_numpy().astype(np.int64)
        ag=tr["side"].to_numpy()
        trades=(tt,np.r_[0,qty.cumsum()],np.r_[0,(qty*np.select([ag==66,ag==65],[1,-1],0)).cumsum()])
        intervals={src["available_ns"][a]:(a,b) for a,b in archive.runs(src)}
        for start,g in region.groupby("segment_start"):
            a,b=intervals[start]
            t=src["available_ns"][a:b]
            bid=src["bid_nano"][a:b]/NS;ask=src["ask_nano"][a:b]/NS
            for p in g.itertuples():
                fields=dict(origin_id=p.origin_id,decision=-1)
                for sec in TERMS:
                    fields[f"net{sec}"]=np.nan
                    fields[f"end{sec}"]=-1
                if p.exit_ns>=0:
                    trigger=p.exit_ns-LAT
                    assert p.entry_ns<=trigger<=t[-1]
                    fields["decision"]=trigger
                    snapshot=state_at(t,bid,ask,trades,p.entry_ns,trigger,p.side,p.vwap)
                    fields.update(snapshot)
                    if qa:
                        cut=t.searchsorted(trigger,"right")
                        cutoff=tt.searchsorted(trigger,"right")
                        clipped=(tt[:cutoff],trades[1][:cutoff+1],trades[2][:cutoff+1])
                        prefix=state_at(t[:cut],bid[:cut],ask[:cut],clipped,p.entry_ns,trigger,p.side,p.vwap)
                        np.testing.assert_allclose(list(prefix.values()),list(snapshot.values()),equal_nan=True)
                    k=t.searchsorted(p.entry_ns,"right")-1
                    for sec in TERMS:
                        end=trigger+sec*NS+LAT
                        if end>t[-1]:continue
                        last=t.searchsorted(end,"right")-1
                        fields[f"net{sec}"]=bid[last]-ask[k] if p.side>0 else bid[k]-ask[last]
                        fields[f"end{sec}"]=end
                    assert np.isclose(fields["net0"],p.follow)
                result.append(fields)
    return result


def main():
    old=LAB/"gc_session_trend_20261124"
    src=pd.read_parquet(old/"data/opportunities.parquet")
    src=src[src.fixed_slot].copy()
    vw=pd.read_parquet(old/"features/features.parquet",columns=["origin_id","o_day_vwap_dist"])
    src=src.merge(vw,on="origin_id",validate="one_to_one")
    src["vwap"]=src.mid-src.side*src.scale*src.o_day_vwap_dist
    cat=archive.replay.source_catalog()
    vals=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,v in enumerate(pool.map(lambda item:day(item,cat),src.groupby("date"))):
            vals.extend(v)
            if j%60==0:print(j+1,len(vals),flush=True)
    full=pd.DataFrame(vals).sort_values("origin_id")
    ref=src.set_index("origin_id").loc[full.origin_id]
    np.testing.assert_allclose(ref.follow,full.net0,equal_nan=True,atol=1e-7)
    ids=np.linspace(0,len(src[src.exit_ns>=0])-1,25,dtype=int)
    sample=src[src.exit_ns>=0].sort_values("signal_ns").iloc[ids]
    for pair in sample.groupby("date"):
        day(pair,cat,True)
    full.to_parquet(HERE/"actions.parquet",index=False)
    (HERE/"verification.json").write_text(json.dumps(dict(rows=len(full),
        prefix_checks=len(sample),original_matches=int(full.net0.count()),
        supported={str(h):int(full[f"net{h}"].count()) for h in TERMS}),indent=2))
    print("complete",len(full),flush=True)


if __name__=="__main__":main()
