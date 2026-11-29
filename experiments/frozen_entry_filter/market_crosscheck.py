"""Independent order replay at the disputed fill; trade-based September GC candles."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource

R=ROOT/"research_results"
OUT=R/"frozen_entry_filter/market_crosscheck"
OUT.mkdir(exist_ok=True)

def at_deadline():
    q=json.loads((R/"frozen_entry_filter/sensitivity/receipt.json").read_text())["quote"]
    m=json.loads((R/"poi_stall_transfer/map/2026-09-11/market_receipt.json").read_text())
    due=q["scheduled_fill_ns"]
    orders={}
    last=None
    # Stop exactly at the last published group available at the deadline.
    end=0
    for b in GlbxZipMboSource(ROOT/m["archive"],m["member"]):
        z=b[(b["instrument_id"]==41271)&(b["publisher_id"]==1)&(b["channel_id"]==22)&(b["ts_recv"]<=due)]
        final=z[z["flags"]&128!=0]
        if len(final):end=int(final[-1]["ts_recv"])
        if b["ts_recv"][-1]>due:break
    for b in GlbxZipMboSource(ROOT/m["archive"],m["member"]):
        z=b[(b["instrument_id"]==41271)&(b["publisher_id"]==1)&(b["channel_id"]==22)&(b["ts_recv"]<=end)]
        for a,s,i,p,v in z[["action","side","order_id","price","size"]].tolist():
            if a==b"R":orders.clear()
            elif a in (b"A",b"M"):
                if v:orders[i]=(s,p,v)
                else:orders.pop(i,None)
            elif a==b"C":
                side,px,old=orders[i]
                if old==v:del orders[i]
                else:orders[i]=(side,px,old-v)
        if len(z):last=z[-1]
        if b["ts_recv"][-1]>end:break
    assert last["flags"]&128
    bids=[p for s,p,v in orders.values() if s==b"B" and v]
    asks=[p for s,p,v in orders.values() if s==b"A" and v]
    result=dict(last=int(last["ts_recv"]),flags=int(last["flags"]),bid_orders=len(bids),ask_orders=len(asks),
                bid=max(bids)/1e9 if bids else None,ask=min(asks)/1e9 if asks else None)
    (OUT/"book.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

def candles():
    frames=[]
    for root in [R/"entry_retest_study/forward/native",R/"frozen_entry_filter/native"]:
        for file in sorted(root.glob("2026-09-*/trades.parquet")):
            t=pd.read_parquet(file)
            ts=pd.to_datetime(t.ts_recv,unit="ns",utc=True).dt.floor("min")
            agg=t.groupby(ts).price.ohlc()
            agg["volume"]=t.groupby(ts)["size"].sum()
            agg["trade_vwap"]=(t.price*t["size"]).groupby(ts).sum()/agg.volume
            frames.append(agg)
    gc=pd.concat(frames).sort_index()
    assert gc.index.is_unique
    gc.to_parquet(OUT/"gc_trade_m1.parquet")
    spot=pd.concat([g[g.timestamp_ms>=gc.index[0].value//10**6] for g in pd.read_csv(ROOT/"data/raw/ctrader/OHLC/xauusd_m1_full.csv",chunksize=500000,usecols=["timestamp_ms","open","high","low","close"])])
    spot.index=pd.to_datetime(spot.timestamp_ms,unit="ms",utc=True)
    pair=gc.join(spot,how="inner",rsuffix="_spot")
    rows=[]
    for day,g in pair.groupby(pair.index.date):
        x=g[["close","close_spot"]].diff().loc[g.index.to_series().diff().eq(pd.Timedelta(minutes=1))]
        active=x[(x!=0).all(axis=1)]
        gx=gc.index[(gc.index.date==day)&(gc.index<=spot.index.max())]
        sx=spot.index[spot.index.date==day]
        rows.append(dict(date=str(day),minutes=len(g),gc_only=len(gx.difference(sx)),spot_only=len(sx.difference(gx)),adjacent=len(x),corr=x.corr().iloc[0,1],
                         nonzero=len(active),sign=(np.sign(active.close)==np.sign(active.close_spot)).mean(),
                         basis=(g.close-g.close_spot).median(),change_mae=(x.close-x.close_spot).abs().mean(),
                         range_mae=((g.high-g.low)-(g.high_spot-g.low_spot)).abs().mean()))
    a=pd.DataFrame(rows)
    a.to_csv(OUT/"overlap.csv",index=False)
    print(len(gc),a.round(3).to_string(index=False),flush=True)

if __name__=="__main__":
    candles()
    at_deadline()
