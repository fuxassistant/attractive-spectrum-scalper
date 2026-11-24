from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/"gc_renko100_20261123/data"))
import build as archive
NS=10**9
FIELDS=["log_elapsed","side_move_re","log_mid_path_re","log_exec_volume","log_contracts_per_dollar",
        "oriented_aggression","log_contracts_per_range","log_price_range_re","log_l1_updates","end_spread_re",
        "max_spread_re","end_oriented_depth_imbalance","quote_ofi_fraction","oriented_depth_scaled_ofi",
        "net_same_price_add_fraction","log_endpoint_depth","observed"]


def cumsum(x):return np.r_[0.,np.cumsum(x,dtype=np.float64)]


def one_day(args,cat):
    day,g=args
    low,high=archive.session_hours.session_bounds_ns(day)
    out=[]
    for utc,region in g.groupby("utc_date"):
        cols=archive.QCOL+["bid_size","ask_size"]
        tab=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=cols,
                    filters=[("available_ns",">=",low),("available_ns","<",high)])
        q={c:tab[c].to_numpy() for c in cols}
        keep=np.r_[np.diff(q["available_ns"])!=0,True]
        q={c:x[keep] for c,x in q.items()}
        trades=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","side"],
            filters=[("ts_recv",">=",low),("ts_recv","<",high)])
        tt,qty,ag=[trades[c].to_numpy() for c in ["ts_recv","size","side"]]
        vol=cumsum(qty);flow=cumsum(qty*np.select([ag==66,ag==65],[1.,-1.],0))
        groups={q["available_ns"][a]:(a,b) for a,b in archive.runs(q)}
        for opening,rows in region.groupby("segment_start"):
            a,b=groups[opening]
            t=q["available_ns"][a:b]
            bid=q["bid_nano"][a:b]/NS;ask=q["ask_nano"][a:b]/NS
            bs=q["bid_size"][a:b].astype(np.float64);az=q["ask_size"][a:b].astype(np.float64)
            mid=(bid+ask)/2
            path=cumsum(np.abs(np.diff(mid)))
            db=np.diff(bid);da=np.diff(ask)
            eb=(db>=0)*bs[1:]-(db<=0)*bs[:-1]
            ea=(da<=0)*az[1:]-(da>=0)*az[:-1]
            ofi=cumsum(eb-ea); turns=cumsum(np.abs(eb)+np.abs(ea))
            added_bid=cumsum(np.maximum(np.diff(bs),0)*(db==0))
            added_ask=cumsum(np.maximum(np.diff(az),0)*(da==0))
            for p in rows.itertuples():
                tensor=np.full((4,len(FIELDS)),np.nan,np.float32);tensor[:,-1]=0.
                left=p.last_minute_end_ns
                right=p.signal_ns
                if left<t[0] or left>=right or p.last_minute_available_ns>right:
                    out.append((p.origin_id,tensor));continue
                assert right<=t[-1] and right-left<=75*NS
                cuts=left+(right-left)*np.arange(5,dtype=np.int64)//4
                ix=t.searchsorted(cuts,"right")-1
                trades_ix=tt.searchsorted(cuts,"right")
                # Timestamp lookup at the signal is exact on the deduplicated physical book.
                assert t[ix[-1]]==right and np.isclose(ask[ix[-1]]-bid[ix[-1]],p.x_spread)
                for j in range(4):
                    u,v=ix[j:j+2];h,k=trades_ix[j:j+2]
                    quantity=vol[k]-vol[h];distance=abs(mid[v]-mid[u])
                    local=mid[u:v+1];rng=local.max()-local.min()
                    depth=bs[v]+az[v]
                    pressure=ofi[v]-ofi[u];activity=turns[v]-turns[u]
                    born_bid=added_bid[v]-added_bid[u];born_ask=added_ask[v]-added_ask[u]
                    tensor[j]=[np.log1p((cuts[j+1]-cuts[j])/NS),p.side*(mid[v]-mid[u])/p.scale,
                        np.log1p((path[v]-path[u])/p.scale),np.log1p(quantity),
                        np.log1p(quantity/distance) if distance>1e-8 else np.nan,
                        p.side*(flow[k]-flow[h])/quantity if quantity>0 else np.nan,
                        np.log1p(quantity/rng) if rng>1e-8 else np.nan,np.log1p(rng/p.scale),
                        np.log1p(v-u),(ask[v]-bid[v])/p.scale,(ask[u:v+1]-bid[u:v+1]).max()/p.scale,
                        p.side*(bs[v]-az[v])/depth if depth else np.nan,
                        p.side*pressure/activity if activity else np.nan,
                        p.side*np.arcsinh(pressure/max(1.,.5*(bs[u]+az[u]+depth))),
                        p.side*(born_bid-born_ask)/(born_bid+born_ask) if born_bid+born_ask else np.nan,
                        np.log1p(depth),1.]
                out.append((p.origin_id,tensor))
    return out


def main():
    rows=pd.read_parquet(HERE.parent/"data/meta.parquet")
    cat=archive.replay.source_catalog()
    records={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,data in enumerate(pool.map(lambda a:one_day(a,cat),rows.groupby("date"))):
            records.update(data)
            if i%75==0:print(i+1,len(records),flush=True)
    assert len(records)==len(rows)
    x=np.stack([records[k] for k in rows.origin_id])
    ok=x[:,:,-1].sum(axis=1)==4
    np.testing.assert_array_equal(ok,rows.last_minute_end_ns.gt(0)&rows.physical_age_s.gt(0))
    tmp=HERE/"gap.tmp.npz"
    np.savez_compressed(tmp,seq=x,origin_id=rows.origin_id.to_numpy())
    tmp.replace(HERE/"gap.npz")
    (HERE/"schema.json").write_text(json.dumps(dict(fields=FIELDS,n=len(rows),
       known=int(ok.sum()),flow_columns=8,book_columns=list(range(8,16)),
       reference="https://arxiv.org/abs/1011.6402",clock="last causal minute end < trade/quote receipt <= signal"),indent=2))
    print("verified",len(rows),int(ok.sum()),flush=True)


if __name__=="__main__": main()
