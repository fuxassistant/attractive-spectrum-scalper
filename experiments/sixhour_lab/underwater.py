"""Conditional information at the first four-dollar liquidation drawdown."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.poi_reversal_cost.build import OUT as OLD
from experiments.small_take_player.inputs import PRINTS
from .weekly import OUT


def joined():
    f=pd.read_parquet(OLD/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    c=pd.read_parquet(OLD/"contact_orders.parquet").query("radius==4")
    for name,cap in (("tight",4.),("wide",8.),("hold",np.inf)):
        e=c[c.cap.eq(cap)][["id","pnl","end","status"]].rename(
            columns={"pnl":name,"end":name+"_end","status":name+"_status"})
        f=f.merge(e,on="id",validate="one_to_one")
    pred=pd.read_parquet(OLD/"predictions.parquet").query("model=='geometry'")
    return f.merge(pred[["id","prob"]],on="id",validate="one_to_one")


def snapshots(g):
    raw,t,b,a,seg=tape(g.day.iloc[0])
    mid=(a+b)/20.
    path=PRINTS/(g.day.iloc[0]+".parquet")
    tr=pd.read_parquet(path,columns=["ts_recv","size","side"]) if path.is_file() else None
    if tr is not None:
        ts=tr.ts_recv.to_numpy()
        qty=tr["size"].to_numpy()
        signed=np.where(tr.side.eq(ord("B")),qty,np.where(tr.side.eq(ord("A")),-qty.astype(float),0))
    rows=[]
    for r in g.itertuples():
        at=r.tight_end-LAT
        j=index_at(raw,t,seg,at)
        k=index_at(raw,t,seg,r.signal+LAT)
        assert min(k,j)>=0 and seg[k]==seg[j]
        px=(b[j] if r.side>0 else a[j])/10.
        loss=r.side*(r.buy_or_sell-px)
        assert loss>=4.-1e-7
        anchor=mid[index_at(raw,t,seg,r.signal)]+r.side*(r.remain+.5)
        row=dict(id=r.id,decision=at,actual_loss=loss,elapsed=(at-r.signal)/NS,
            payload_spread=(a[j]-b[j])/10.,room_now=r.side*(anchor-mid[j])-.5,
            peak_gain=max(0.,np.max(r.side*((b[k:j+1] if r.side>0 else a[k:j+1])/10.-r.buy_or_sell))))
        for sec in (10,60,180):
            start=at-sec*NS
            i=index_at(raw,t,seg,start)
            if i<0 or seg[i]!=seg[j]: continue
            sample=mid[np.searchsorted(t,np.arange(start,at+1,NS),"right")-1]
            changes=np.diff(sample)
            nz=changes[changes!=0]
            delta=r.side*(sample[-1]-sample[0])
            row[f"drift{sec}"]=delta
            row[f"eff{sec}"]=delta/max(.05,abs(changes).sum())
            row[f"flips{sec}"]=np.sum(nz[:-1]*nz[1:]<0)
            row[f"width{sec}"]=np.ptp(sample)
            if tr is not None:
                left,right=np.searchsorted(ts,[start,at],side="right")
                volume=qty[left:right].sum()
                row[f"vol{sec}"]=np.log1p(volume)
                row[f"imb{sec}"]=r.side*signed[left:right].sum()/max(1.,volume)
                row[f"impact{sec}"]=delta*100/max(1.,volume)
        rows.append(row)
    return rows


def run():
    f=joined()
    stops=f[f.tight_status==2]
    with ThreadPoolExecutor(2) as pool:
        records=[r for block in pool.map(snapshots,(g for _,g in stops.groupby("day"))) for r in block]
    s=pd.DataFrame(records)
    assert len(s)==len(stops) and s.id.is_unique
    s.to_parquet(OUT/"stop_snapshots.parquet",index=False)


if __name__=="__main__":
    run()
