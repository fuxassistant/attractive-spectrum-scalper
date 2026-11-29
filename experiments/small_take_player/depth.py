"""September two-unit executable prices at all valid publications during candidate lives."""
import json

import numpy as np
import pandas as pd

from experiments.poi_persistence.depth import reconstruct
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from .inputs import NS, OUT, ROOT, SEP, STEP, book, is_sep, offers


def build(day, group):
    dest=OUT/"depth"/(day+".parquet")
    if dest.exists():
        return
    q=book(day)
    t,b,a,bs,az=(q[c].to_numpy() for c in ["available_ns","bid_nano","ask_nano","bid_size","ask_size"])
    need=np.zeros(len(t),bool)
    for clock in group.signal_ns:
        need[max(0,t.searchsorted(clock,"right")-1):t.searchsorted(clock+302*NS,"right")]=True
    ix=np.flatnonzero(need & q.valid.to_numpy() & (b>0)&(a>b)&(bs>0)&(az>0))
    rec=json.loads((SEP/day/"market_receipt.json").read_text())
    pub,inst,ch=rec["route"]
    blocks=[]
    for block in GlbxZipMboSource(ROOT/rec["archive"],rec["member"]):
        z=block[(block["publisher_id"]==pub)&(block["instrument_id"]==inst)&
                (block["channel_id"]==ch)&(block["ts_recv"]<=t[ix[-1]])]
        if len(z):
            blocks.append(z)
        if block["ts_recv"][-1]>t[ix[-1]]:
            break
    raw=np.concatenate(blocks)
    del blocks
    ends=np.flatnonzero(raw["flags"]&128)
    pos=ends[np.searchsorted(raw["ts_recv"][ends],t[ix],"right")-1]
    np.testing.assert_array_equal(raw["ts_recv"][pos],t[ix])
    bb,aa=reconstruct(raw["action"].view("u1"),raw["side"].view("u1"),raw["price"],
                      raw["size"],raw["order_id"].astype("int64"),pos,b[ix],a[ix],bs[ix],az[ix])
    if not ((bb>0)&(aa>0)&(bb<=b[ix])&(aa>=a[ix])).all():
        raise ValueError(f"Unverified or missing second unit: {day}")
    np.testing.assert_array_equal(bb[bs[ix]>=2],b[ix][bs[ix]>=2])
    np.testing.assert_array_equal(aa[az[ix]>=2],a[ix][az[ix]>=2])
    assert (bb%STEP==0).all() and (aa%STEP==0).all()
    data=pd.DataFrame(dict(t=t[ix],bid2=(bb//STEP).astype("int32"),ask2=(aa//STEP).astype("int32")))
    tmp=dest.with_suffix(".partial")
    data.to_parquet(tmp,index=False,compression="zstd")
    tmp.replace(dest)
    print(day,len(data),"verified",flush=True)


if __name__=="__main__":
    (OUT/"depth").mkdir(parents=True,exist_ok=True)
    for day,g in offers().groupby("day"):
        if is_sep(day):
            build(day,g)
