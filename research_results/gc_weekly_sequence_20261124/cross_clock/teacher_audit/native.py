"""Clock/censor probes reconstructed from the physical quote stream and a separate Renko implementation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from economics import HERE,CROSS,RUN,load,NS
sys.path.insert(0,str(RUN/'small_bricks'))
from build_small import archive,OLD


def probes():
    _,d=load()
    early=d.trigger_5.eq(1)
    cases={'early_vs_timer':early&d.timer_known,'same_timer':d.trigger_5.eq(0),
           'timer_unknown':early&~d.timer_known,'both_unknown':d.exit_5.lt(0)}
    for name,mask in cases.items():
        a=d[mask]
        # Fixed calendar quantiles within a censor/clock stratum; exclude neither side nor outcome.
        for ix in np.linspace(0,len(a)-1,5,dtype=int):
            yield name,a.iloc[ix]


def coarse_packets(t,mid,zero):
    step=5*NS;ons=np.flatnonzero((mid-zero)%step==0)
    if not len(ons):return np.empty(0,np.int64),np.empty(0,np.int64)
    j=ons[0];g=int(mid[j]);previous=0;out=[];side=[]
    for k in np.flatnonzero(np.diff(mid[j:])!=0)+j+1:
        price=int(mid[k]);s=1 if price>g else -1
        size=abs(price-g)//step
        if size<1+(previous==-s):continue
        g+=s*size*step;previous=s;out.append(t[k]);side.append(s)
    return np.array(out,dtype=np.int64),np.array(side,dtype=np.int64)


def main():
    dates=pd.read_csv(OLD/'data/sessions.csv').set_index(['date','symbol']);cat=archive.replay.source_catalog()
    out=[]
    for name,r in probes():
        deadline=int(r.entry_ns)+900_100_000_000
        _,session_end=archive.session_hours.session_bounds_ns(r.date)
        chunk=pq.read_table(Path(cat[r.utc_date][0]['market'])/'quotes.parquet',columns=archive.QCOL,
             filters=[('available_ns','>=',int(r.segment_start)),('available_ns','<',min(session_end,deadline+6*NS))],use_threads=False)
        df=chunk.to_pandas().drop_duplicates('available_ns',keep='last')
        t=df.available_ns.to_numpy();b=df.bid_nano.to_numpy();a=df.ask_nano.to_numpy()
        ok=df.valid.to_numpy()&df.epoch.eq(r.epoch).to_numpy()&(b>0)&(a>b)
        continuous=ok&np.r_[True,np.diff(t)<=5*NS]
        breaks=np.flatnonzero(~continuous);end=breaks[0] if len(breaks) else len(t)
        t=t[:end];a=a[:end];b=b[:end]
        assert t[0]==r.segment_start
        if deadline>t[-1]:assert r.support_end_ns==t[-1]
        at,sg=coarse_packets(t,(b+a)//2,int(dates.at[(r.date,r.symbol),'zero']))
        prev=np.flatnonzero(at<=r.signal_ns)
        side=0 if not len(prev) else sg[prev[-1]]*r.side
        age=np.nan if not len(prev) else (r.signal_ns-at[prev[-1]])/NS
        assert side==r.alignment_5
        np.testing.assert_allclose(age,r.age_5,rtol=1e-6,equal_nan=True)
        candidates=at[(at>r.signal_ns)&(sg==-r.side)&(at<r.entry_ns+900*NS)]
        trigger=int(candidates[0]) if len(candidates) else -1
        exit_at=max(int(r.entry_ns),trigger)+100_000_000 if trigger>=0 else deadline
        actual=exit_at if exit_at<=t[-1] else -1
        assert actual==r.exit_5 and bool(deadline<=t[-1])==r.timer_known
        fill=t.searchsorted(r.entry_ns,'right')-1
        for label,target,f,i in [('large',actual,r.follow_5,r.opp_5),('timer',deadline,r.timer_f,r.timer_i)]:
            known=0<=target<=t[-1]
            last=t.searchsorted(target,'right')-1 if known else -1
            cash=(np.array([b[last]-a[fill],b[fill]-a[last]])/NS if known else np.array([np.nan,np.nan]))
            if r.side<0:cash=cash[::-1]
            np.testing.assert_allclose(cash,[f,i],equal_nan=True,atol=1e-6)
            out.append(dict(stratum=name,clock=label,origin_id=r.origin_id,fold=r.fold_id,side=r.side,known=known,
                 matched_dollars=True,observed_age_s=age,computed_end_ns=target if known else -1,
                 entry_bid=b[fill]/NS if r.entry_ns<=t[-1] else np.nan,entry_ask=a[fill]/NS if r.entry_ns<=t[-1] else np.nan,
                 exit_bid=b[last]/NS if known else np.nan,exit_ask=a[last]/NS if known else np.nan,
                 follow=cash[0],invert=cash[1]))
    pd.DataFrame(out).to_csv(HERE/'physical_probes.csv',index=False)
    print('Independent source probes',len(out))


if __name__=='__main__':main()
