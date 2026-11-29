"""Executable actions at a forecast price boundary and five minutes after contact."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/"gc_renko100_20261123/data"))
import build as native

NS=10**9
LAT=NS//10


def day(chunk,catalog):
    date,rows=chunk
    low,high=native.session_hours.session_bounds_ns(date)
    records=[]
    for utc,g in rows.groupby("utc_date"):
        rec=catalog[utc][0]
        qt=pq.read_table(Path(rec["market"])/"quotes.parquet",columns=native.QCOL,
            filters=[("available_ns",">=",low),("available_ns","<",high)])
        q={c:qt[c].to_numpy() for c in native.QCOL}
        unique=np.r_[np.diff(q["available_ns"])!=0,True]
        q={c:a[unique] for c,a in q.items()}
        tr=pq.read_table(native.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","price","side"],
            filters=[("ts_recv",">=",low),("ts_recv","<",high)])
        tt,sz,px,ag=[tr[c].to_numpy() for c in ("ts_recv","size","price","side")]
        vol=np.r_[0,sz.astype(np.int64).cumsum()]
        flow=np.r_[0,(sz.astype(np.int64)*np.select([ag==66,ag==65],[1,-1],0)).cumsum()]
        pricevol=np.r_[0.,np.cumsum(sz*px,dtype=np.float64)]
        blocks={q["available_ns"][a]:(a,b) for a,b in native.runs(q)}
        for opening,s in g.groupby("segment_start"):
            a,b=blocks[opening]
            t=q["available_ns"][a:b]
            bid=q["bid_nano"][a:b]/NS
            ask=q["ask_nano"][a:b]/NS
            mid=(bid+ask)/2
            for p in s.itertuples():
                initial=p.entry_ns
                k=t.searchsorted(initial,"right")-1
                first=p.maturity_15_ns if p.first_15 in ("up","down") else -1
                side=1 if p.first_15=="up" else -1 if p.first_15=="down" else 0
                close_moment=first if first>=0 else initial+900*NS
                close=close_moment+LAT
                row=dict(origin_id=p.origin_id,first_ns=first,touch_side=side,
                         aligned_exit_ns=close if close<=t[-1] else -1,
                         aligned_follow=np.nan,aligned_invert=np.nan,contact_entry_ns=-1,
                         contact_exit_ns=-1,breakout=np.nan,fade=np.nan)
                if close<=t[-1]:
                    j=t.searchsorted(close,"right")-1
                    go_long=bid[j]-ask[k]
                    go_short=bid[k]-ask[j]
                    row["aligned_follow"],row["aligned_invert"]=(go_long,go_short) if p.side==1 else (go_short,go_long)
                if first>=0:
                    j=t.searchsorted(first,"left")
                    assert t[j]==first and side*(mid[j]-mid[k])>=4-1e-6
                    cross=first+LAT
                    out=cross+300*NS+LAT
                    if cross<=t[-1]: row["contact_entry_ns"]=cross
                    if out<=t[-1]:
                        fk,lk=t.searchsorted([cross,out],"right")-1
                        lo=bid[lk]-ask[fk]
                        sh=bid[fk]-ask[lk]
                        row.update(contact_exit_ns=out,breakout=lo if side==1 else sh,fade=sh if side==1 else lo)
                    left,split,right=tt.searchsorted([initial,(initial+first)//2,first],side="right")
                    v=vol[right]-vol[left]
                    early=vol[split]-vol[left]
                    late=vol[right]-vol[split]
                    signed=lambda a,b: side*(flow[b]-flow[a])/(vol[b]-vol[a]) if vol[b]>vol[a] else np.nan
                    internal_vwap=(pricevol[right]-pricevol[left])/v if v else np.nan
                    row.update(speed_s=(first-initial)/NS,move_usd=side*(mid[j]-mid[k]),
                        contact_spread=ask[j]-bid[j],origin_mark=side*(mid[j]-mid[k]),
                        relative_to_origin=side*p.side,contact_mid=mid[j],volume=float(v),
                        contracts_per_dollar=v/abs(mid[j]-mid[k]),early_flow=signed(left,split),
                        late_flow=signed(split,right),signed_flow=signed(left,right),
                        late_share=late/v if v else np.nan,
                        contact_vwap_dist=side*(mid[j]-internal_vwap),
                        contact_day_dist=side*(mid[j]-p.frozen_day_vwap))
                records.append(row)
    return records


def main():
    old=LAB/"gc_session_trend_20261124"
    source=pd.read_parquet(LAB/"gc_break_risk_20261124/data/paths.parquet")
    static=pd.read_parquet(old/"data/opportunities.parquet",columns=["origin_id","side","scale","mid"])
    ref=pd.read_parquet(old/"features/features.parquet",columns=["origin_id","o_day_vwap_dist"])
    vwap=static.merge(ref,on="origin_id",validate="one_to_one")
    vwap["frozen_day_vwap"]=vwap.mid-vwap.side*vwap.scale*vwap.o_day_vwap_dist
    source=source.merge(vwap[["origin_id","frozen_day_vwap"]],on="origin_id",validate="one_to_one")
    cat=native.replay.source_catalog()
    records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,chunk in enumerate(pool.map(lambda c:day(c,cat),source.groupby("date"))):
            records+=chunk
            if i%70==0: print(i+1,len(records),flush=True)
    d=pd.DataFrame(records).sort_values("origin_id")
    assert d.origin_id.nunique()==len(source) and len(d)==len(source)
    np.testing.assert_allclose(d.fade.notna(),d.breakout.notna())
    assert (d.breakout+d.fade).dropna().le(1e-6).all()
    compare=d.merge(source[["origin_id","first_15","net_timer15"]],on="origin_id",validate="one_to_one")
    z=compare.first_15.eq("none")
    np.testing.assert_allclose(compare.loc[z,"net_timer15"],compare.loc[z,"aligned_follow"],equal_nan=True,atol=1e-6)
    tmp=HERE/"actions.tmp.parquet"
    d.to_parquet(tmp,index=False)
    tmp.replace(HERE/"actions.parquet")
    print("ready",len(d),d.aligned_follow.count(),d.breakout.count(),flush=True)


if __name__=="__main__": main()
