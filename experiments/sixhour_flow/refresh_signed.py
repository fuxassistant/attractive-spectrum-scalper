"""Refresh the September signed-only columns after their raw reconstruction."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from .features import panels,per_day,OUT
from .organizer import DEST


def run():
    frame=panels()
    frame=frame[frame.date>"2026-09-01"]
    with ThreadPoolExecutor(2) as pool:
        new=pd.DataFrame([row for block in pool.map(per_day,(g for _,g in frame.groupby("date"))) for row in block])
    signed=[f"f{w}_flow" for w in (30,120,600)]
    new=new.set_index("uid")
    for name in ("features","grid9","grid60","return"):
        path=OUT/(name+".parquet")
        old=pd.read_parquet(path).set_index("uid")
        ids=old.index.intersection(new.index)
        assert len(ids)>50 and new.loc[ids,signed].notna().any().all()
        # A changed trade path would also alter the unsigned measurements.
        for col in ("f30_volume","f120_impact","f600_pressure"):
            assert np.allclose(old.loc[ids,col],new.loc[ids,col],equal_nan=True)
        old.loc[ids,signed]=new.loc[ids,signed]
        old.reset_index().to_parquet(path,index=False)
    for path in DEST.glob("2026-09-*.parquet"):
        if path.stem<="2026-09-01": continue
        event=pd.read_parquet(path)
        if event["w60_signed"].notna().any(): continue
        from .features import trades_source,NS
        tr=pd.read_parquet(trades_source(path.stem))
        t=tr.ts_recv.to_numpy()
        vol=tr["size"].to_numpy()
        flow=vol*tr.side.map({65:-1.,66:1.,78:0.}).fillna(0.).to_numpy()
        for w in (15,60,300):
            offsets=[]
            for r in event.itertuples():
                a,b=t.searchsorted([r.decision_ns-w*NS,r.decision_ns],"right")
                offsets.append(r.side*flow[a:b].sum()/vol[a:b].sum() if b>a else np.nan)
            event[f"w{w}_signed"]=offsets
        event.to_parquet(path,index=False,compression="zstd")


if __name__=="__main__":
    run()
