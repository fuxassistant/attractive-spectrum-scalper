"""Track past BBO visits and displayed lots at each *absolute* proposed limit price."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .passive import signals,DEST,DEPTH,NS


def at_price(times,prices,sizes,now,limit,side):
    duration=np.diff(np.r_[times,now])/NS;at=prices==limit
    begins=np.flatnonzero(at&np.r_[True,~at[:-1]])
    stops=np.flatnonzero(at&np.r_[~at[1:],True]);completed=stops[stops<len(at)-1]
    dwell=duration[at].sum();cross=side*(prices-limit)<0
    return dict(visits=int(len(begins)),dwell=float(dwell),beyond=float(duration[cross].sum()),
                last_prior_age=(now-times[completed[-1]+1])/NS if len(completed) else np.nan,
                last_prior_lots=float(sizes[completed[-1]]) if len(completed) else np.nan,
                avg_at_lots=float(sizes[at]@duration[at]/dwell) if dwell else np.nan)


def one(pair):
    day,g=pair;q=book(day);t=q.available_ns.to_numpy();bs=q.bid_size.to_numpy();az=q.ask_size.to_numpy();bp=q.bid_nano.to_numpy()//100_000_000;ap=q.ask_nano.to_numpy()//100_000_000
    ep=q.epoch.to_numpy();good=q.valid.to_numpy()&(bs>0)&(az>0)&(ap>bp)&(bp>0);edge=np.r_[True,(np.diff(t)>15*NS)|(np.diff(ep)!=0)|(good[1:]!=good[:-1])];seg=np.where(good,np.cumsum(edge),-1);result=[]
    for r in g.itertuples():
        now=r.signal;i=t.searchsorted(now,'right')-1;prices=(bp if r.side==1 else ap);sizes=bs if r.side==1 else az
        for depth in DEPTH:
            level=prices[i]-r.side*int(round(10*depth));rec=dict(id=r.id,day=day,depth=depth,signal=r.signal,limit=level/10.)
            for sec in (5,30,120):
                lo=now-sec*NS;j=t.searchsorted(lo,'right')-1
                if j<0 or seg[i]<0 or seg[j]!=seg[i] or lo-t[j]>15*NS:continue
                clocks=t[j:i+1].copy();clocks[0]=lo
                measures=at_price(clocks,prices[j:i+1],sizes[j:i+1],now,level,r.side)
                rec.update({k+str(sec):v for k,v in measures.items()})
            result.append(rec)
    return result


def run():
    f=signals();out=[]
    with ThreadPoolExecutor(2) as pool:
        for g in pool.map(one,f.groupby('day')):out.extend(g)
    z=pd.DataFrame(out);assert not z.duplicated(['id','depth']).any() and len(z)==len(f)*3
    z.to_parquet(DEST/'price_visits.parquet',index=False);stats=[]
    for depth,r in z.groupby('depth'):
        stats.append(dict(depth=depth,n=len(r),seen_before30=int(r.last_prior_age30.notna().sum()),seen_before120=int(r.last_prior_age120.notna().sum()),
            median_visits30=r.visits30.median(),median_dwell30=r.dwell30.median()))
    pd.DataFrame(stats).to_csv(DEST/'price_visits_coverage.csv',index=False)


if __name__=='__main__':run()
