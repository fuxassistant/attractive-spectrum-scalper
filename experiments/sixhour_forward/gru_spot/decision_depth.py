"""Recover native 1/2-oz VWAP at decision receipt T, strictly before an order's T+100ms fill."""
import argparse
import json
import numpy as np
import pandas as pd

from .close_wait_market import OUT as PREVIOUS
from .fee_context import OUT
from .market import DEST,WEEKS,flat,packets


def run(week):
    dest=OUT/"depth_at_decision"
    dest.mkdir(exist_ok=True,parents=True)
    receipt=dest/(week+"_receipt.json")
    if receipt.exists():return
    columns=["week","day","available_ms","decision_source_ns","decision_bid","decision_ask","decision_one_bid","decision_one_ask"]
    g=pd.read_parquet(DEST/"schedule.parquet",columns=columns,filters=[("week","=",week)])
    g=g.dropna(subset=["decision_source_ns"])
    assert (g.decision_source_ns<=g.available_ms*1_000_000).all()
    ids=np.sort(g.decision_source_ns.unique().astype(np.int64))
    pool=pd.read_parquet(PREVIOUS/(week+"_depth.parquet"))
    old=pool[pool.source_ns.isin(ids)].copy()
    missing=np.setdiff1d(ids,old.source_ns.to_numpy())
    if len(missing):
        new=(packets if week=="2026-08-10" else flat)(week,missing)
        old=pd.concat([old,new],ignore_index=True)
    assert old.source_ns.is_unique and set(old.source_ns)==set(ids)
    d=g.merge(old,left_on="decision_source_ns",right_on="source_ns",validate="many_to_one")
    for col in ("bid","ask","one_bid","one_ask"):
        np.testing.assert_allclose(d[col],d["decision_"+col],atol=1e-7,rtol=0,equal_nan=True)
    d=d[["week","day","available_ms","decision_source_ns","bid","ask","one_bid","one_ask","two_bid","two_ask"]].copy()
    assert (d.two_bid<=d.one_bid+1e-8).all() and (d.two_ask>=d.one_ask-1e-8).all()
    d.to_parquet(dest/(week+".parquet"),index=False,compression="zstd")
    receipt.write_text(json.dumps(dict(week=week,clocks=len(d),existing=len(ids)-len(missing),rebuilt=len(missing),
        max_receipt_minus_decision_ns=int((d.decision_source_ns-d.available_ms*1_000_000).max()))))
    print(week,len(d),len(missing),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["flat","packets"])
    mode=p.parse_args().mode
    for week in WEEKS:
        if (week=="2026-08-10")==(mode=="packets"):run(week)
