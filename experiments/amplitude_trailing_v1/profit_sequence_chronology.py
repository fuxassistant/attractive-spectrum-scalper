"""Audit the local sequence by time and origin, with independently recomputed availability checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .profit_sequence_data import DEST,SOURCE,KEY,PRICE,FLOW,NS,save_json
from . import profit_data
from .verify import _sources,_native,ROOT
from spectrum.market.calendar import MarketCalendar


def run(root):
    out=root/"development_chronology"
    out.mkdir(exist_ok=True)
    receipts=[]
    result=[]
    sources=_sources({"start_date":"2025-10-01","end_exclusive":"2026-03-01"})
    calendar=MarketCalendar()
    for date,src in sorted(sources.items()):
        if date>="2026-03-01":
            raise ValueError("Development audit crossed boundary")
        folder=root/"tapes"/date
        meta=pd.read_parquet(folder/"meta.parquet")
        tape=np.load(folder/"x.npy",mmap_mode="r")
        if len(meta)==0:
            continue
        # Test independently normalized features, gap support, orientations and sibling equalities.
        fs=profit_data.source_flow(date)
        ts,epochs,admitted,raw=fs
        for j in np.unique(np.linspace(0,len(meta)-1,min(4,len(meta)),dtype=int)):
            r=meta.iloc[j]
            origin=int(r.origin_ns)
            gate=int(r.gate_ns)
            quote_file=ROOT/src["market"]/"quotes.parquet"
            n=_native(quote_file,origin,calendar,int(r.scale_s),int(np.ceil((gate-origin)/NS))+1)
            if n is None:
                raise ValueError("Gate with no independently admitted path")
            qt,bid,ask,epoch=n
            # Count all published books, including ties at the same available_ns. Prices below use the last at a tie.
            published=pq.read_table(quote_file,columns=["available_ns"],filters=[("available_ns",">",gate-92*NS),("available_ns","<=",gate)],
                                    use_threads=False).column(0).to_numpy()
            side=int(r.side)
            risk=float(r.risk)
            gi=qt.searchsorted(gate,"right")-1
            gmid=(bid[gi]+ask[gi])/2
            for sec in [0,1,4,9,18,37,58,77,89]:
                instant=gate-sec*NS
                i=qt.searchsorted(instant,"right")-1
                earlier=qt.searchsorted(instant-NS,"right")-1
                obs=tape[j,89-sec]
                if i<0 or instant-qt[i]>5*NS:
                    equal=not np.isfinite(obs).any()
                else:
                    p=[side*((bid[i]+ask[i])/2-gmid)/risk,
                        side*(bid[i]+ask[i]-bid[earlier]-ask[earlier])/2/risk if earlier>=0 and instant-NS-qt[earlier]<=5*NS else np.nan,
                        (ask[i]-bid[i])/risk,np.log1p(published.searchsorted(instant,"right")-published.searchsorted(instant-NS,"right")) if earlier>=0 and instant-NS-qt[earlier]<=5*NS else np.nan,
                        (instant-qt[i])/NS]
                    f=profit_data.flow_at(instant,epoch,side,fs)
                    expected=p+[f.get(k,np.nan) for k in FLOW]
                    equal=np.allclose(obs,expected,rtol=2e-5,atol=1e-5,equal_nan=True)
                if not equal:
                    raise AssertionError(f"Native history mismatch {date} {origin} {sec}: {obs} vs {expected}")
                result.append(dict(date=date,origin_ns=origin,gate_ns=gate,side=side,seconds_before_gate=sec,quote_fresh=np.isfinite(obs[0]),flow_available=np.isfinite(obs[len(PRICE)])))
        groups=meta.groupby(["origin_ns","gate_ns","scale_s","side"]).indices
        pairs=0
        for ii in groups.values():
            if len(ii)>1:
                np.testing.assert_allclose(tape[ii],np.broadcast_to(tape[ii[0]],tape[ii].shape),rtol=0,atol=0,equal_nan=True)
                pairs+=len(ii)-1
        receipts.append(dict(date=date,gates=len(meta),unique_clocks=meta.gate_ns.nunique(),repeated_target_siblings=pairs,
            flow_missing=1-float(np.isfinite(tape[:,:,len(PRICE)]).mean()),quote_missing=1-float(np.isfinite(tape[:,:,0]).mean())))
    pd.DataFrame(result).to_parquet(out/"independent_sample.parquet",index=False)
    pd.DataFrame(receipts).to_csv(out/"support_and_siblings.csv",index=False)
    save_json(out/"receipt.json",dict(status="PASS",dates=len(receipts),native_instants=len(result),
        sampled_gates=sum(1 for v in result if v["seconds_before_gate"]==0),checked_prefix_seconds=[0,1,4,9,18,37,58,77,89],
        equal_sibling_arrays=sum(v["repeated_target_siblings"] for v in receipts)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    run(p.parse_args().root)
