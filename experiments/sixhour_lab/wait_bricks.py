"""Publish new entry decisions only after completed price changes on the native tape."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.poi_reversal_cost.contact import exit_contact
from .day_budget import universe
from .weekly import OUT


@njit
def points(t,mid,seg,i,end,signal,side,center,step):
    accepted=[i]
    span=mid[i]
    for k in range(i+1,end):
        if seg[k]!=seg[i]:return accepted,1
        if side*(center-mid[k])<=.5+1e-8:return accepted,2
        if abs(mid[k]-span)>=step-1e-8:
            accepted.append(k);span=mid[k]
            if len(accepted)>=13:return accepted,3
    return accepted,0


def one(g):
    data=tape(g.day.iloc[0])
    raw,t,b,a,seg=data
    mid=(a+b)/20.
    rows=[]
    for r in g.itertuples():
        i=index_at(raw,t,seg,r.signal)
        if i<0:raise ValueError(r.id)
        end=t.searchsorted(r.deadline_ns-LAT,"left")
        for step in (.5,1.):
            indices,why=points(t,mid,seg,i,end,r.signal,r.side,r.center,step)
            prior=mid[i];maximum=minimum=0.;directions=[];last_time=r.signal;last_index=i
            for k,j in enumerate(indices):
                stamp=max(int(t[j]),r.signal)
                if stamp+LAT>=r.deadline_ns:continue
                d=r.side*(mid[j]-mid[i])
                portion=r.side*(mid[last_index:j+1]-mid[i])
                maximum=max(maximum,portion.max());minimum=min(minimum,portion.min())
                change=r.side*(mid[j]-prior)
                directions.append(np.sign(change))
                row=dict(id=r.id,day=r.day,split=r.split,step=step,k=k,signal=stamp,parent=r.signal,
                    side=r.side,admitted=r.admitted,remaining=r.side*(r.center-mid[j])-.5,
                    minutes=(r.deadline_ns-stamp)/(60*NS),spread=(a[j]-b[j])/10.,
                    change=change,net_move=d,rebound=d-minimum,retreat=maximum-d,
                    recent_dir=sum(directions[-3:]),interval=(stamp-last_time)/NS,
                    elapsed=(stamp-r.signal)/NS)
                for sec in (10,60):
                    start=stamp-sec*NS
                    m=index_at(raw,t,seg,start)
                    stable=m>=0 and seg[m]==seg[j]
                    if stable:
                        obs=mid[np.searchsorted(t,np.arange(start,stamp+1,NS),"right")-1]
                        z=np.diff(obs);nz=z[z!=0]
                        drift=r.side*(obs[-1]-obs[0])
                        row.update({f"speed{sec}":drift,f"eff{sec}":drift/max(.05,np.abs(z).sum()),
                            f"flips{sec}":int((nz[1:]*nz[:-1]<0).sum())})
                for cap in (4.,np.inf):
                    val,done,status=exit_contact(data,stamp,r.deadline_ns,r.side,r.center,cap)
                    tag="tight" if np.isfinite(cap) else "clock"
                    row[tag]=val;row[tag+"_end"]=done;row[tag+"_status"]=status
                rows.append(row)
                prior=mid[j];last_time=stamp;last_index=j
    return rows


def run():
    f,days=universe(all_candidates=True)
    with ThreadPoolExecutor(2) as pool:
        rows=[row for sample in pool.map(one,(g for _,g in f.groupby("day"))) for row in sample]
    s=pd.DataFrame(rows)
    assert not s.duplicated(["id","step","k"]).any()
    assert s.groupby(["id","step"]).signal.apply(lambda x:(x.diff().dropna()>0).all()).all()
    s.to_parquet(OUT/"wait_bricks.parquet",index=False,compression="zstd")


if __name__=="__main__":run()
