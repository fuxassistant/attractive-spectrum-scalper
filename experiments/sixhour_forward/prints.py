"""Publish trade sides directly from original MBO and prove alignment with unsided print cache."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd

from spectrum.market.source import DbnSource
from .source import OUT,ROOT,MARKETS


def extract(receipt):
    day=receipt["date"]
    publisher,instrument,channel=receipt["route"]
    src=DbnSource(ROOT/receipt["archive"],receipt["member"])
    parts=[]
    for block in src:
        q=block[(block["action"]==b"T")&(block["publisher_id"]==publisher)&(block["instrument_id"]==instrument)&
                (block["channel_id"]==channel)]
        if len(q):
            parts.append(pd.DataFrame(dict(ts_recv=q["ts_recv"].astype(np.int64),price=q["price"]/1e9,
                size=q["size"].astype(np.int64),side=q["side"].astype("|S1").view(np.uint8))))
    assert src.sha256==receipt["sha256"]
    f=pd.concat(parts,ignore_index=True)
    prior=pd.read_parquet(MARKETS/"map"/day/"trades.parquet")
    for col in ["ts_recv","price","size"]:
        assert np.array_equal(f[col],prior[col]),(day,col)
    assert f.side.isin([65,66,78]).all()
    f.to_parquet(OUT/"inputs/prints"/(day+".parquet"),index=False,compression="zstd")
    return dict(day=day,rows=len(f),sides={str(k):int(v) for k,v in f.side.value_counts().items()})


if __name__=="__main__":
    dest=OUT/"inputs/prints";dest.mkdir(exist_ok=True)
    inputs=json.loads((OUT/"inputs/contract_census.json").read_text())
    with ThreadPoolExecutor(2) as pool:manifest=list(pool.map(extract,inputs))
    (dest/"receipt.json").write_text(json.dumps(manifest,indent=2))
