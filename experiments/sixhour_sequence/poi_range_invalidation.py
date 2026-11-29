"""Stop inventory which has moved outside the original range, including future winning cycles."""
import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .dataset import OUT


@njit
def failure(data,start,until,side,threshold):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,start)
    if i<0:return -1
    for j in range(i,np.searchsorted(t,until,"left")):
        if seg[j]!=seg[i]:return -1
        px=(b[j] if side==1 else a[j])/10.
        if side*(px-threshold)<=1e-8:return max(start,t[j])
    return 0


def adjusted(data,r,multiple):
    original=r.status,r.endX,r.pnlX,"unchanged",0
    if r.entry<0 or r.side==0 or r.entry>=r.expiry:return original
    if r.status<0 and r.method!="market":return original
    cutoff=r.expiry
    if r.status==2:
        terminal=r.exit-(LAT if r.method=="market" else 0)
        cutoff=min(cutoff,terminal)
    if cutoff<=r.entry:return original
    outside=r.lower-3*multiple if r.side==1 else r.upper+3*multiple
    when=failure(data,r.entry,cutoff,r.side,outside)
    if when<=0:return original
    if r.method!="market" and r.status==2 and r.exit<when+LAT:
        return r.status,r.endX,r.pnlX,"other_filled_during_cancel",when
    close=when+(LAT if r.method=="market" else 2*LAT)
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,r.entry);j=index_at(raw,t,seg,close)
    if i<0 or j<i or seg[i]!=seg[j]:return -1,-1,np.nan,"stop_unknown",when
    price=(b[j] if r.side==1 else a[j])/10.
    return 3,close,r.side*(price-r.opening),"outside",when


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    original=pd.read_parquet(OUT/"poi_range_pairs.parquet").query("horizon=='landmark'")
    core=original[original.method.eq("market")][["id","stage","lower","upper"]]
    fifo=pd.concat([pd.read_parquet(p) for p in sorted((OUT/"range_fifo_days").glob("*_pairs.parquet"))],ignore_index=True)
    fifo=fifo[fifo.horizon.eq("landmark")].merge(core,on=["id","stage"],validate="one_to_one")
    f=pd.concat([original,fifo],ignore_index=True)
    out=[]
    for n,(day,g) in enumerate(f.groupby("day"),1):
        raw,t,b,a,seg=tape(day)
        keep=np.r_[np.diff(t)!=0,True]
        data=(raw,t[keep],b[keep],a[keep],seg[keep])
        for r in g.itertuples():
            for multiple in [1,2]:
                st,end,cash,why,when=adjusted(data,r,multiple)
                out.append(dict(id=r.id,stage=r.stage,day=day,split=r.split,method=r.method,signal=r.signal,
                   base_status=r.status,base_end=r.endX,base_cash=r.pnlX,score=r.score,gate=r.gate,
                   entry=r.entry,side=r.side,opening=r.opening,expiry=r.expiry,lower=r.lower,upper=r.upper,
                   multiple=multiple,status=st,endX=end,pnlX=cash,reason=why,stop_signal=when))
        if n%30==0:print("residual stop native dates",n,flush=True)
    pd.DataFrame(out).to_parquet(OUT/"poi_range_invalidation.parquet",index=False)


if __name__=="__main__":run()
