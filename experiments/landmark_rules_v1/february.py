"""Materialize compact GCJ6 observations from published trades, quotes and the matched capture clock."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from spectrum.market.calendar import MarketCalendar
from spectrum.features.pipeline import compute
from spectrum.representation.representation import ledger_releases, scheduled_open
from . import context

ROOT=Path("data/derived/full_mbo_v1")
TRADES=Path("data/derived/vwap_bands_week_v1")
DEST=Path("research_results/landmark_rules_v1/feb_days")
DATES=[f"2026-02-{n:02}" for n in range(2,7)]
NS=10**9


def materialize(item):
    date=item["date"]
    capture=ROOT/"market"/item["key"]
    assert item["eligible"] and item["symbol"]=="GCJ6"
    s=pd.read_parquet(capture/"seconds.parquet")
    q=pd.read_parquet(capture/"quotes.parquet",columns=["t_ns","available_ns"])
    assert q.t_ns.is_monotonic_increasing
    release=ledger_releases(s,q)
    del q
    tr=pd.read_parquet(TRADES/f"{date}_trades.parquet")
    assert tr.recv_ns.is_monotonic_increasing and tr.source_ordinal.is_unique
    assert tr.quantity.gt(0).all() and tr.available_ns.ge(tr.recv_ns).all()
    # Sub-second transient epochs can have prints but no 1s endpoint. Exclude every mixed/misaligned bucket below.
    tr["bucket"]=(tr.recv_ns//NS+1)*NS
    g=tr.groupby("bucket",sort=False)
    reference=g.price_nano.transform("first")
    px=(tr.price_nano-reference)/NS
    tr["delta_q"]=tr.quantity*px
    tr["sq_q"]=tr.quantity*px**2
    b=g.agg(volume=("quantity","sum"),reference=("price_nano","first"),delta=("delta_q","sum"),
            sq=("sq_q","sum"),valid=("valid","all"),available=("available_ns","max"),
            e1=("epoch","min"),e2=("epoch","max"))
    b=b.reindex(s.t_ns,fill_value=0)
    volume=b.volume.to_numpy()
    delta=np.divide(b.delta,volume,out=np.zeros(len(b)),where=volume>0)
    s["trade_volume"]=volume
    s["trade_price_mean"]=b.reference.to_numpy()/NS+np.asarray(delta)
    s["trade_price_m2"]=np.maximum(0.,b.sq.to_numpy()-volume*np.asarray(delta)**2)
    tally=s[["c_trade_buy","c_trade_sell","c_trade_unknown"]].sum(axis=1).diff()
    matched=tally.eq(volume)
    edges=s.epoch.eq(s.epoch.shift())&s.t_ns.diff().eq(NS)&s.valid&s.valid.shift(fill_value=False)
    s["trade_moments_valid"]=matched&(release<np.iinfo("int64").max)&((volume==0)|
             (b.valid.to_numpy(dtype=bool)&(b.e1.to_numpy()==s.epoch)&(b.e2.to_numpy()==s.epoch)))
    s["trade_moments_available_ns"]=np.maximum(release,b.available.to_numpy(dtype=np.int64))
    s["available_ns"]=np.maximum.accumulate(np.maximum(s.available_ns,s.trade_moments_available_ns))
    # Frozen reference mask and the original catalog admission exclude non-tradable fragments.

    fmask=pd.read_parquet(Path(item["features"])/"features.parquet",columns=["t_ns","entry_allowed","reference_observed_open"])
    assert np.array_equal(fmask.t_ns,s.t_ns)
    s["reference_observed_open"]=fmask.reference_observed_open
    c=compute(s,("motion","flow","spectral","spectral_activity","volatility_vwap_exact"))
    names=list(dict.fromkeys(context.MOTION+context.VWAP+context.FLOW+context.FFT+context.WALL_COLUMNS))
    data={k:s[k] for k in ("t_ns","available_ns","epoch")}
    data["admissible"]=c.admitted&fmask.entry_allowed
    for n in names:
        data[n]=c.values[n]
        data[n+"__known"]=c.masks[n]
    feat=pd.DataFrame(data)
    fast=s[["t_ns","epoch","bid","ask","mid","available_ns","valid","book_valid"]].copy()
    fast["decision_open"]=scheduled_open(s.t_ns)
    fast["fresh_2s"]=s.valid&s.book_valid&scheduled_open(s.t_ns-1)&(s.age_ns<=2*NS)
    d=context.build(feat,fast)
    anchors=context.anchor_frame(date,d)
    directory=DEST/date
    directory.mkdir(exist_ok=True,parents=True)
    for name,frame in (("features",feat),("fast",fast)):
        frame.to_parquet(directory/(name+".parquet"),compression="zstd",index=False)
    return dict(date=date,symbol=item["symbol"],capture=item["key"],trade_rows=len(tr),
                valid_comparable_buckets=int(edges.sum()),volume_mismatches_masked=int((edges&~matched).sum()),
                known_walls=int(d["wall_known"].sum()),anchors=len(anchors),inside=int(anchors.inside.sum()),
                t_print_source=str(TRADES/f"{date}_trades.parquet"),market=str(capture))


if __name__=="__main__":
    items=json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    result=[]
    for item in items:
        if item["date"] in DATES:
            row=materialize(item)
            result.append(row)
            print(row,flush=True)
    assert [r["date"] for r in result]==DATES
    (DEST/"receipt.json").write_text(json.dumps(result,indent=2))

