"""Independent slice checks for the as-of flow, size and order-flow-imbalance inputs."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_gap import HERE,archive


def main():
    meta=pd.read_parquet(HERE.parent/"data/meta.parquet")
    bundle=np.load(HERE/"gap.npz")
    x=bundle["seq"]
    np.testing.assert_array_equal(bundle["origin_id"],meta.origin_id)
    cat=archive.replay.source_catalog()
    checks=0
    select=pd.concat([meta[meta.date.eq(day)&meta.physical_age_s.gt(.1)].sample(5,random_state=83)
                    for day in ["2025-10-20","2025-11-03","2026-03-03","2026-06-24","2026-08-03"]])
    for utc,g in select.groupby("utc_date"):
        q=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL+["bid_size","ask_size"]).to_pandas()
        q=q.drop_duplicates("available_ns",keep="last").set_index("available_ns")
        trades=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","side"]).to_pandas()
        clock=trades.ts_recv.to_numpy()
        for row in g.itertuples():
            # Truncate the physical book to the decision before measuring each token.
            available=q[q.epoch.eq(row.epoch)&(q.index>=row.segment_start)&(q.index<=row.signal_ns)]
            at=available.index.to_numpy()
            start=row.last_minute_end_ns
            cuts=start+np.arange(5,dtype=np.int64)*(row.signal_ns-start)//4
            trade_indices=clock.searchsorted(cuts,"right")
            for j in range(4):
                l,r=at.searchsorted(cuts[j:j+2],"right")-1
                b=available.iloc[l:r+1]
                m=(b.bid_nano+b.ask_nano)/2e9
                flow=trades.iloc[trade_indices[j]:trade_indices[j+1]]
                obs=x[row.Index,j]
                np.testing.assert_allclose(obs[1],row.side*(m.iloc[-1]-m.iloc[0])/row.scale,atol=1e-6)
                np.testing.assert_allclose(obs[3],np.log1p(flow["size"].sum()),atol=1e-6)
                bq=b.bid_size.astype(float);aq=b.ask_size.astype(float)
                bdelta=b.bid_nano.diff();adelta=b.ask_nano.diff()
                eb=bq*bdelta.ge(0) - bq.shift()*bdelta.le(0)
                ea=aq*adelta.le(0) - aq.shift()*adelta.ge(0)
                denominator=(eb.abs()+ea.abs()).sum()
                if denominator:
                    np.testing.assert_allclose(obs[12],row.side*(eb-ea).sum()/denominator,atol=1e-6)
                depth=bq.iloc[-1]+aq.iloc[-1]
                np.testing.assert_allclose(obs[11],row.side*(bq.iloc[-1]-aq.iloc[-1])/depth,atol=1e-6)
                checks+=1
    proof=dict(inputs_truncated_to_signal=True,origins=len(select),independent_gap_tokens=checks)
    (HERE/"verification.json").write_text(json.dumps(proof,indent=2))
    print(proof)


if __name__=="__main__":main()
