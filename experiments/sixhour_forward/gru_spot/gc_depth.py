"""Recover two-contract market VWAP from published GC FIFO events on overlapping weeks."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from experiments.poi_persistence.depth import reconstruct
from experiments.sixhour_exit.passive import sources
from experiments.small_take_player.inputs import book
from spectrum.market.queue import capture_tapes
from .market import DEST


def daily_bounds(sample,tape,day):
    pending=sample.gc_route_known.eq(True)&sample.gc_dec_seg.ge(0)&sample.gc_dec_seg.eq(sample.gc_fill_seg)
    valid=sample[pending].copy()
    q=book(day)
    t=q.available_ns.to_numpy()
    same=np.flatnonzero(tape["flags"]&128)
    raw=tape["ts"][same]
    np.testing.assert_array_equal(raw[np.r_[True,raw[1:]!=raw[:-1]]],t)
    queries=(valid.available_ms.to_numpy(dtype=np.int64)*1_000_000)+100_000_000
    ix=np.searchsorted(t,queries,"right")-1
    assert np.all(ix>=0)
    ui,reverse=np.unique(ix,return_inverse=True)
    bids,asks,bs,az=[q[c].to_numpy()[ui] for c in ("bid_nano","ask_nano","bid_size","ask_size")]
    assert np.all(bs>0) and np.all(az>0)
    ends=same[np.searchsorted(raw,t[ui],"right")-1]
    b2,a2=reconstruct(tape["action"],tape["side"],tape["price"],tape["size"],tape["order_id"],ends,bids,asks,bs,az)
    np.testing.assert_array_equal(b2[bs>=2],bids[bs>=2])
    np.testing.assert_array_equal(a2[az>=2],asks[az>=2])
    for val,ref in ((bids,"gc_fill_bid"),(asks,"gc_fill_ask")):
        np.testing.assert_allclose(val[reverse]/1e9,valid[ref],rtol=0,atol=1e-8)
    assert np.all((b2<0)|(b2<=bids)) and np.all((a2<0)|(a2>=asks))
    return pd.DataFrame(dict(day=day,available_ms=valid.available_ms,source_ns=t[ix],bid2=np.where(b2>0,b2/1e9,np.nan)[reverse],
        ask2=np.where(a2>0,a2/1e9,np.nan)[reverse],code_bid=b2[reverse],code_ask=a2[reverse]))


def evaluate():
    root=DEST/"gc_depth"
    tables=pd.concat([pd.read_parquet(p) for p in sorted((root/"days").glob("*.parquet"))],ignore_index=True)
    fills=pd.read_parquet(DEST/"fixed_orders.parquet").merge(tables,on=["day","available_ms"],how="left",validate="many_to_one")
    fills["gc_depth_px"]=np.where(fills.quantity.eq(1),fills.gc_px,np.where(fills.delta.gt(0),fills.ask2,fills.bid2))
    fills["depth_cash"]=-fills.delta*fills.gc_depth_px
    fills["depth_cost"]=fills.gc_cash-fills.depth_cash
    ok=fills.depth_cash.notna()
    assert (fills.loc[ok,"depth_cost"]>=-1e-7).all()
    assert not fills.loc[fills.gc_cash.isna(),"depth_cash"].notna().any()
    f=fills.groupby(["model","week","day","episode"],as_index=False).agg(changes=("delta","size"),priced=("depth_cash","count"),
        gc_actual=("depth_cash","sum"),depth_cost=("depth_cost","sum"),thin=("gc_thin","sum"))
    f.loc[f.priced.ne(f.changes),"gc_actual"]=np.nan
    e=pd.read_parquet(DEST/"fixed_episodes.parquet")
    k=["model","week","day","episode"]
    e=e.merge(f[k+["gc_actual","depth_cost","thin"]],on=k,validate="one_to_one")
    e=e[e.episode.ge(0)&e.spot_held_gap.notna()]
    e.to_parquet(root/"episodes.parquet",index=False,compression="zstd")
    daily=fills.groupby(["model","week","day"],as_index=False).agg(changes=("delta","size"),priced=("depth_cash","count"),
        pnl=("depth_cash","sum"),top=("gc_cash","sum"),extra_crossing=("depth_cost","sum"),thin=("gc_thin","sum"))
    daily.loc[daily.priced.ne(daily.changes),["pnl","top"]]=np.nan
    daily.to_csv(root/"daily.csv",index=False)
    rows=[]
    for model,g in e.groupby("model"):
        for week,p in [*g.groupby("week"),("all",g)]:
            q=p.dropna(subset=["spot","gc_actual"])
            rows.append(dict(model=model,week=week,total=len(p),common=len(q),days=q.day.nunique(),turnover=q.turnover.sum(),
                spot=q.spot.sum(),source=q.source.sum(),gc=q.gc_actual.sum(),gc_top=q.gc_top.sum(),gc_depth_spent=q.depth_cost.sum(),
                thin_orders=q.thin.sum(),gc_all_determined=p.gc_actual.count()))
    pd.DataFrame(rows).to_csv(root/"paired.csv",index=False)


def run():
    root=DEST/"gc_depth"
    folder=root/"days"
    folder.mkdir(exist_ok=True,parents=True)
    market=pd.read_parquet(DEST/"schedule.parquet")
    catalog=sources()
    by_input=defaultdict(list)
    for day,g in market.groupby("day"):
        if day not in catalog or (folder/(day+".parquet")).exists():continue
        ref=catalog[day]
        by_input[(ref["archive"],ref["member"])].append(ref)
    for (archive,member),parts in by_input.items():
        for key,tape in capture_tapes(archive,member,parts):
            day=next(v["day"] for v in parts if v["key"]==key)
            result=daily_bounds(market[market.day==day],tape,day)
            result.to_parquet(folder/(day+".parquet"),index=False,compression="zstd")
            print(day,len(result),flush=True)
    evaluate()


if __name__=="__main__":run()
