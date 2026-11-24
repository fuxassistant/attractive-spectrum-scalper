"""Audit first price cross, both native fills, and traded effort from untampered quote prefixes."""
import json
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


def main():
    m=pd.read_parquet(HERE.parent/"data/meta.parquet")
    z=m.merge(pd.read_parquet(HERE/"actions.parquet"),on="origin_id",validate="one_to_one")
    sample=pd.concat([z[z.date==day].sample(4,random_state=93) for day in ["2025-10-20","2025-11-03",
                         "2026-01-30","2026-03-03","2026-06-24","2026-08-03"]])
    cat=archive.replay.source_catalog()
    n_quotes,n_flows=0,0
    for utc,g in sample.groupby("utc_date"):
        qt=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL).to_pandas()
        qt=qt.drop_duplicates("available_ns",keep="last").set_index("available_ns")
        tapes=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","price","size","side"]).to_pandas()
        tt=tapes.ts_recv.to_numpy()
        for row in g.itertuples():
            limit_np=qt[qt.epoch.eq(row.epoch)&(qt.index>=row.segment_start)]
            t=limit_np.index
            def at(ns):return limit_np.iloc[t.searchsorted(ns,side="right")-1]
            entry=at(row.entry_ns)
            midpoint=0.5*(entry.bid_nano+entry.ask_nano)/NS
            horizon=limit_np[(t>row.entry_ns)&(t<=row.entry_ns+900*NS)]
            mid=(horizon.bid_nano+horizon.ask_nano)/2/NS
            reached=mid[(mid-midpoint).abs()>=4-1e-9]
            if row.first_ns>=0:
                assert len(reached) and reached.index[0]==row.first_ns
                hit=at(row.first_ns)
                mt=(hit.bid_nano+hit.ask_nano)/2/NS
                np.testing.assert_allclose((hit.ask_nano-hit.bid_nano)/NS,row.contact_spread,atol=1e-8)
                prefix=tapes.iloc[tt.searchsorted(row.entry_ns,"right"):tt.searchsorted(row.first_ns,"right")]
                assert prefix["size"].sum()==row.volume
                if len(prefix):
                    vwap=np.average(prefix.price,weights=prefix["size"])
                    signed=np.sign(np.where(prefix.side==66,1,np.where(prefix.side==65,-1,0)))
                    np.testing.assert_allclose(row.touch_side*(mt-vwap),row.contact_vwap_dist,atol=1e-5)
                    np.testing.assert_allclose(row.touch_side*np.average(signed,weights=prefix["size"]),row.signed_flow)
                    n_flows+=1
                if row.contact_exit_ns>=0:
                    enter,exit_=at(row.contact_entry_ns),at(row.contact_exit_ns)
                    vals=[(exit_.bid_nano-enter.ask_nano)/NS,(enter.bid_nano-exit_.ask_nano)/NS]
                    if row.touch_side==-1:vals.reverse()
                    np.testing.assert_allclose(vals,[row.breakout,row.fade],atol=1e-7)
                    n_quotes+=2
            if row.aligned_exit_ns>=0:
                end=at(row.aligned_exit_ns)
                vals=[(end.bid_nano-entry.ask_nano)/NS,(entry.bid_nano-end.ask_nano)/NS]
                if row.side==-1:vals.reverse()
                np.testing.assert_allclose(vals,[row.aligned_follow,row.aligned_invert],atol=1e-7)
                n_quotes+=2
    proof=dict(origins=len(z),known_aligned=int(z.aligned_follow.notna().sum()),known_contacts=int(z.breakout.notna().sum()),
               independently_sampled=len(sample),independent_quote_cash=n_quotes,independent_flow_prefixes=n_flows)
    (HERE/"verification.json").write_text(json.dumps(proof,indent=2))
    print(proof,flush=True)


if __name__=="__main__": main()
