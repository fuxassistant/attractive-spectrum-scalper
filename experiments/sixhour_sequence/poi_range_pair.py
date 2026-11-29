"""Replay a bounded two-sided cycle and liquidate all residual inventory on native GC."""
import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS,LAT,index_at
from experiments.small_take_player.inputs import is_sep
from .dataset import OUT,RES,ROOT
from .poi_quote_risk_fit import FLOOR


@njit
def crossing(t,b,a,sg,i,start,end,low,high,want):
    j=np.searchsorted(t,start,"right")-1
    for k in range(j,np.searchsorted(t,end,"left")):
        if sg[k]!=sg[i]:return -1,0
        if (want==0 or want==1) and a[k]<=low:return max(start,t[k]),1
        if (want==0 or want==-1) and b[k]>=high:return max(start,t[k]),-1
    return 0,0


@njit
def market_cycle(data,signal,horizon,low,high):
    raw,t,b,a,sg=data
    i=index_at(raw,t,sg,signal)
    if i<0:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    t1,side=crossing(t,b,a,sg,i,signal,horizon,low,high,0)
    if t1<0:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    if not t1:
        j=index_at(raw,t,sg,horizon)
        if j<i or sg[j]!=sg[i]:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
        return 0,horizon,-1,-1,0,np.nan,np.nan,0.
    opening=t1+LAT
    j=index_at(raw,t,sg,opening)
    if j<i or sg[j]!=sg[i]:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    paid=(a[j] if side==1 else b[j])/10.
    t2=0
    if opening<horizon:
        t2,_=crossing(t,b,a,sg,i,opening,horizon,low,high,-side)
    if t2<0:return -1,-1,opening,-1,side,paid,np.nan,np.nan
    closing=(t2 if t2>0 else max(horizon,opening))+LAT
    k=index_at(raw,t,sg,closing)
    if k<j or sg[k]!=sg[i]:return -1,-1,opening,-1,side,paid,np.nan,np.nan
    exit_px=(b[k] if side==1 else a[k])/10.
    return (2 if t2>0 else 1),closing,opening,closing,side,paid,exit_px,side*(exit_px-paid)


@njit
def resting_cycle(data,prints,signal,horizon,low,high):
    raw,t,b,a,sg=data
    times,prices,sides=prints
    i=index_at(raw,t,sg,signal)
    arrival=signal+LAT
    acknowledgement=horizon+LAT
    j=index_at(raw,t,sg,arrival)
    if i<0 or j<i or sg[j]!=sg[i]:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    bought=-1;sold=-1
    buy_px=low/10.;sell_px=high/10.
    if arrival<acknowledgement:
        if a[j]<=low:bought=arrival;buy_px=a[j]/10.
        if b[j]>=high:sold=arrival;sell_px=b[j]/10.
    begin=np.searchsorted(times,arrival,"right");end=np.searchsorted(times,acknowledgement,"left")
    for k in range(begin,end):
        if bought<0 and sides[k]==65 and prices[k]<=low-1:bought=times[k]
        if sold<0 and sides[k]==66 and prices[k]>=high+1:sold=times[k]
        if bought>=0 and sold>=0:break
    if bought>=0 and sold>=0:
        done=max(bought,sold)
        use=index_at(raw,t,sg,done)
        if use<j or sg[use]!=sg[i] or bought==sold:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
        side=1 if bought<sold else -1
        paid=buy_px if side==1 else sell_px
        exit_px=sell_px if side==1 else buy_px
        return 2,done,min(bought,sold),done,side,paid,exit_px,side*(exit_px-paid)
    stop=index_at(raw,t,sg,acknowledgement)
    if stop<j or sg[stop]!=sg[i]:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    if max(bought,sold)<0:return 0,acknowledgement,-1,-1,0,np.nan,np.nan,0.
    side=1 if bought>=0 else -1
    opening=max(bought,sold)
    paid=buy_px if side==1 else sell_px
    done=acknowledgement+LAT
    k=index_at(raw,t,sg,done)
    if k<stop or sg[k]!=sg[i]:return -1,-1,-1,-1,0,np.nan,np.nan,np.nan
    exit_px=(b[k] if side==1 else a[k])/10.
    return 1,done,opening,done,side,paid,exit_px,side*(exit_px-paid)


def trade_tape(day):
    path=ROOT/"data/derived/trades_v1"/(day+".parquet")
    if is_sep(day) or not path.exists():
        path=RES/"sixhour_forward/inputs/prints"/(day+".parquet")
    f=pd.read_parquet(path,columns=["ts_recv","price","side","size"])
    price=f.price.to_numpy(dtype=float)
    ticks=np.rint(price*10).astype(np.int32)
    assert np.max(abs(ticks/10.-price),initial=0)<1e-5 and np.all(f["size"]>0)
    ts=f.ts_recv.to_numpy()
    assert np.all(np.diff(ts)>=0)
    return ts,ticks,f.side.to_numpy()


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    targets=pd.read_parquet(OUT/"poi_passage_targets.parquet")
    selected=targets[targets.day.ge(FLOOR)&targets.radius.eq(3)&
             targets.horizon.isin(["sec120","brick6","landmark"])&targets.state.ne(-2)]
    predictions=pd.read_parquet(OUT/"poi_passage_predictions.parquet")
    forecast=predictions[predictions.task.eq("both")&predictions.model.eq("poi_flow")&predictions.radius.eq(3)]
    keys=["id","stage","horizon"]
    selected=selected.merge(forecast[keys+["p","train_q75"]],on=keys,validate="one_to_one")
    rows=[]
    for n,(day,g) in enumerate(selected.groupby("day"),1):
        raw,t,b,a,sg=tape(day)
        keep=np.r_[np.diff(t)!=0,True]
        if not keep.all():t,b,a,sg=(x[keep] for x in (t,b,a,sg))
        data=(raw,t,b,a,sg)
        tr=trade_tape(day)
        for r in g.itertuples():
            i=index_at(raw,t,sg,r.signal)
            assert i>=0
            mid2=int(a[i])+int(b[i])
            low=(mid2-60)//2;high=(mid2+61)//2
            horizon=int(r.deadline if r.end==r.deadline-1 else r.end)
            for name,outcome in [("market",market_cycle(data,r.signal,horizon,low,high)),
                ("trade_through",resting_cycle(data,tr,r.signal,horizon,low,high))]:
                status,free,entry,exit_,side,px,final,pnl=outcome
                rows.append(dict(id=r.id,day=day,stage=r.stage,horizon=r.horizon,split=r.split,
                    method=name,signal=r.signal,expiry=horizon,lower=low/10.,upper=high/10.,score=r.p,
                    gate=r.train_q75,status=status,endX=free,entry=entry,exit=exit_,side=side,
                    opening=px,closing=final,pnlX=pnl))
        if n%30==0:print("range-pair native days",n,flush=True)
    final=pd.DataFrame(rows)
    assert len(final)==2*len(selected)
    final.to_parquet(OUT/"poi_range_pairs.parquet",index=False)


if __name__=="__main__":run()
