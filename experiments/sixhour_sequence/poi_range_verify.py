"""Rebuild known cycle paths with vector searches and verify all portfolio occupancy."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from experiments.small_take_player.inputs import book
from experiments.landmark_level_routes.paths import NS,LAT
from .dataset import OUT
from .poi_range_pair import trade_tape


def quote(t,b,a,stamp):
    i=t.searchsorted(stamp,"right")-1
    return b[i],a[i]


def positions(t,b,a,start,end,low,high):
    i=t.searchsorted(start,"right")-1
    j=t.searchsorted(end,"left")
    if end<=start or j<=i:return []
    lo=np.flatnonzero(a[i:j]<=low+1e-8)
    hi=np.flatnonzero(b[i:j]>=high-1e-8)
    possible=[]
    if len(lo):possible.append((max(start,int(t[i+lo[0]])),1))
    if len(hi):possible.append((max(start,int(t[i+hi[0]])),-1))
    return sorted(possible)


def independent(r,t,b,a,pt,pp,side):
    low,high=r.lower,r.upper
    if r.method=="market":
        triggers=positions(t,b,a,r.signal,r.expiry,low,high)
        if not triggers:return 0,r.expiry,-1,0,np.nan,np.nan,0.
        when,direction=triggers[0];enter=when+LAT
        bb,aa=quote(t,b,a,enter);paid=aa if direction==1 else bb
        other=[x for x in positions(t,b,a,enter,r.expiry,low,high) if x[1]!=direction]
        close=(other[0][0] if other else max(enter,r.expiry))+LAT
        bb,aa=quote(t,b,a,close);exit_px=bb if direction==1 else aa
        return (2 if other else 1),close,enter,direction,paid,exit_px,direction*(exit_px-paid)
    arrival=r.signal+LAT
    ack=r.expiry+LAT
    bb,aa=quote(t,b,a,arrival)
    lo=low;hi=high
    mask=(pt>arrival)&(pt<ack)
    buys=pt[mask&(side==65)&(pp/10.<=low-.1+1e-8)]
    sells=pt[mask&(side==66)&(pp/10.>=high+.1-1e-8)]
    bought=(int(buys[0]) if len(buys) else None)
    sold=(int(sells[0]) if len(sells) else None)
    if aa<=low+1e-8:bought=arrival;lo=aa
    if bb>=high-1e-8:sold=arrival;hi=bb
    if bought is None and sold is None:return 0,ack,-1,0,np.nan,np.nan,0.
    if bought is not None and sold is not None:
        direction=1 if bought<sold else -1
        return 2,max(bought,sold),min(bought,sold),direction,lo if direction==1 else hi,hi if direction==1 else lo,hi-lo
    direction=1 if bought is not None else -1
    enter=bought if direction==1 else sold
    paid=lo if direction==1 else hi
    close=ack+LAT
    bb,aa=quote(t,b,a,close);exit_px=bb if direction==1 else aa
    return 1,close,enter,direction,paid,exit_px,direction*(exit_px-paid)


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    f=pd.read_parquet(OUT/"poi_range_pairs.parquet")
    sample=f[f.status.ge(0)]
    days=np.random.default_rng(82415).choice(sorted(sample.day.unique()),size=7,replace=False)
    checked=0;cases=set()
    for day in days:
        raw=book(day)
        keep=~raw.available_ns.duplicated(keep="last")
        t,b,a=(raw.loc[keep,c].to_numpy() for c in ["available_ns","bid_nano","ask_nano"])
        b=b/NS;a=a/NS
        pt,pp,side=trade_tape(day)
        g=sample[sample.day.eq(day)]
        for _,cell in g.groupby(["stage","method","status"]):
            for r in cell.sample(min(len(cell),3),random_state=9173).itertuples():
                status,end,begin,di,px,final,net=independent(r,t,b,a,pt,pp,side)
                assert (status,end,begin,di)==(r.status,r.endX,r.entry,r.side)
                np.testing.assert_allclose([px,final,net],[r.opening,r.closing,r.pnlX],atol=1e-7,equal_nan=True)
                cases.add((r.method,r.status))
                checked+=1
    ledger=pd.read_parquet(OUT/"poi_range_ledger.parquet")
    for _,g in ledger.sort_values("signal").groupby(["day","stage","horizon","method","gate"]):
        if len(g)>1:assert np.all(g.signal.to_numpy()[1:]>=g.endX.to_numpy()[:-1])
        missing=np.flatnonzero(g.status.to_numpy()<0)
        assert not len(missing) or missing[0]==len(g)-1
    complete=sample[sample.status.eq(2)&sample.method.eq("trade_through")]
    assert (complete.pnlX+1e-7>=complete.upper-complete.lower).all()
    (OUT/"poi_range_verification.json").write_text(json.dumps(dict(
        dates=sorted(str(d) for d in days),independent_complete_or_partial_paths=checked,
        statuses=sorted([list(z) for z in cases]),account_rows=len(ledger),
        nonoverlap=True,limit_rounding_and_cycle_price_checked=len(complete)),indent=2),encoding="utf8")


if __name__=="__main__":run()
