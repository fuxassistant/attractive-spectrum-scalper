"""Build a sensitivity where the currently executable side itself must cross the boundary."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.landmark_level_routes.paths import index_at, LAT
from .dataset import OUT
from .poi_passage_data import RADII, first_sides


@njit
def best_sides(times,bids,asks,seg,i,n,side,radii):
    mid0=(bids[i]+asks[i])/20.
    hit=np.full((len(radii),2),-1,np.int64)
    left=2*len(radii)
    for k in range(i+1,n):
        if seg[k]!=seg[i]:break
        upper=bids[k]/10.-mid0
        lower=mid0-asks[k]/10.
        toward=upper if side>0 else lower
        away=lower if side>0 else upper
        for j,radius in enumerate(radii):
            if hit[j,0]<0 and toward>=radius-1.e-8:hit[j,0]=times[k];left-=1
            if hit[j,1]<0 and away>=radius-1.e-8:hit[j,1]=times[k];left-=1
        if left==0:break
    return hit


def daily_sides(targets,data):
    raw,t,b,a,seg=data
    keep=np.r_[np.diff(t)!=0,True]
    if not keep.all():t,b,a,seg=(x[keep] for x in (t,b,a,seg))
    rows=[]
    midpoint=(b+a)/20.
    for (identifier,stage),g in targets.groupby(["id","stage"],sort=False):
        first=g.iloc[0]
        signal=int(g.signal.iat[0])
        i=index_at(raw,t,seg,signal)
        last=t.searchsorted(g.deadline.iat[0],"left")
        assert i>=0
        when=best_sides(t,b,a,seg,i,last,int(first.side),RADII)
        mid_hits=first_sides(t,midpoint,seg,i,last,int(first.side),RADII)
        opening=index_at(raw,t,seg,signal+LAT)
        for r in g.itertuples():
            z=int(np.searchsorted(RADII,r.radius))
            plus,minus=when[z]
            p=plus>=0 and plus<=r.end
            m=minus>=0 and minus<=r.end
            if r.state<0:status=r.state
            elif p and m:status=3 if plus<minus else 4
            elif p:status=1
            elif m:status=2
            else:status=0
            if r.state>=0:
                if p:assert r.first_plus>=0 and r.first_plus<=plus
                if m:assert r.first_minus>=0 and r.first_minus<=minus
            order={}
            if r.radius==3 and r.horizon in ["sec120","brick6","landmark"] and r.state!=-2:
                resolved=[int(u) for u in mid_hits[z] if 0<=u<=r.end]
                expiry=r.deadline if r.end==r.deadline-1 else r.end
                trigger=min(resolved) if resolved else expiry
                out=max(signal+LAT,trigger)+LAT
                liq=index_at(raw,t,seg,out)
                ok=((bool(resolved) or r.state>=0) and signal+LAT<r.deadline and
                    opening>=i and liq>=opening and seg[i]==seg[opening]==seg[liq])
                if ok:
                    positive=(b[liq]-a[opening])/10. if r.side>0 else (b[opening]-a[liq])/10.
                    negative=(b[opening]-a[liq])/10. if r.side>0 else (b[liq]-a[opening])/10.
                    order=dict(net_toward=positive,net_away=negative,order_end=out)
                else:order=dict(net_toward=np.nan,net_away=np.nan,order_end=-1)
            rows.append(dict(id=identifier,stage=stage,day=r.day,split=r.split,
                horizon=r.horizon,radius=r.radius,mid_state=r.state,side_state=status,
                executable_plus=int(plus) if status>=0 and p else -1,
                executable_minus=int(minus) if status>=0 and m else -1,
                net_toward=order.get("net_toward",np.nan),net_away=order.get("net_away",np.nan),
                order_end=int(order.get("order_end",-1))))
    return rows


def save(all_rows):
    d=pd.DataFrame(all_rows)
    d.to_parquet(OUT/"poi_passage_executable.parquet",index=False)
    result=[]
    for (stage,horizon,radius),g in d.groupby(["stage","horizon","radius"]):
        for split,z in [("all",g),*list(g.groupby("split"))]:
            k=z[z.mid_state.ge(0)]
            same=k[k.mid_state.gt(0)&k.side_state.gt(0)]
            changed=(same.mid_state.isin([1,3])!=same.side_state.isin([1,3]))
            result.append(dict(stage=stage,horizon=horizon,radius=radius,split=split,known=len(k),
                any_mid=k.mid_state.gt(0).sum(),any_side=k.side_state.gt(0).sum(),
                both_mid=k.mid_state.ge(3).sum(),both_side=k.side_state.ge(3).sum(),
                agreed_first=(~changed).sum(),flipped_first=changed.sum()))
    pd.DataFrame(result).to_csv(OUT/"poi_passage_executable.csv",index=False)
