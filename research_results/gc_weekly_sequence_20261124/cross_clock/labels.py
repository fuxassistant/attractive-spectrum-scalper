"""A genuine separate Renko clock for liquidation of existing small-brick entries."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent; RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_bricks'))
from build_small import NS,LATENCY,archive,OLD
from spectrum.features.renko import _crossings


def clock(t,mid,zero,scale):
    step=int(round(scale*NS))
    exact=np.flatnonzero((mid-zero)%step==0)
    if not len(exact):return np.empty(0,dtype='int64'),np.empty(0,dtype='int64')
    start=exact[0]
    changes=np.r_[True,np.diff(mid[start:])!=0]
    qt=t[start:][changes];price=mid[start:][changes]
    rows=np.array(_crossings(price,step,2),dtype='int64')[:-1]
    return qt[rows[:,0]],rows[:,3]


def make(g,t,bid,ask,q,direction):
    s=g.signal_ns.to_numpy();f=g.entry_ns.to_numpy();side=g.side.to_numpy()
    previous=q.searchsorted(s,'right')-1
    startdir=np.zeros(len(g),dtype=np.int8);age=np.full(len(g),np.nan)
    obs=previous>=0
    startdir[obs]=side[obs]*direction[previous[obs]]
    age[obs]=(s[obs]-q[previous[obs]])/NS
    next_reverse=np.full(len(g),-1,dtype='int64')
    for sign in [-1,1]:
        targets=q[direction==-sign]
        pos=np.flatnonzero(side==sign)
        index=targets.searchsorted(s[pos],'right')
        valid=index<len(targets)
        next_reverse[pos[valid]]=targets[index[valid]]
    deadline=f+900*NS
    byflip=(next_reverse>=0)&(next_reverse<deadline)
    exit_at=np.where(byflip,np.maximum(next_reverse,f),deadline)+LATENCY
    exit_at=np.where(exit_at<=t[-1],exit_at,-1)
    a=t.searchsorted(f,'right')-1;b=np.maximum(0,t.searchsorted(exit_at,'right')-1)
    known=(f<=t[-1])&(exit_at>=0)
    long=np.where(known,(bid[b]-ask[a])/NS,np.nan)
    short=np.where(known,(bid[a]-ask[b])/NS,np.nan)
    return dict(exit=exit_at,follow=np.where(side>0,long,short),opp=np.where(side>0,short,long),
        alignment=startdir,age=age.astype(np.float32),reverse=next_reverse,
        trigger=np.where(known,byflip.astype(float),np.nan))


def day(pair,catalog,session):
    date,group=pair
    lo,hi=archive.session_hours.session_bounds_ns(date);parts=[]
    for utc,g in group.groupby('utc_date'):
        qt=pq.read_table(Path(catalog[utc][0]['market'])/'quotes.parquet',columns=archive.QCOL,
                         filters=[('available_ns','>=',lo),('available_ns','<',hi)],use_threads=False)
        q={c:qt[c].to_numpy() for c in qt.column_names};uniq=np.r_[np.diff(q['available_ns'])!=0,True]
        q={c:v[uniq] for c,v in q.items()}
        spans={q['available_ns'][i]:(i,j) for i,j in archive.runs(q)}
        for segment,h in g.groupby('segment_start'):
            i,j=spans[segment];t,bid,ask=[q[k][i:j] for k in ('available_ns','bid_nano','ask_nano')]
            mid=(bid+ask)//2;zero=int(session.loc[(date,h.symbol.iat[0]),'zero'])
            res={'origin_id':h.origin_id.to_numpy()}
            for scale in (2.,5.):
                ticks,dirs=clock(t,mid,zero,scale)
                values=make(h,t,bid,ask,ticks,dirs)
                for key,value in values.items():res[f'{key}_{int(scale)}']=value
            for scale,subset in h.groupby('scale'):
                ticks,dirs=clock(t,mid,zero,scale)
                values=make(subset,t,bid,ask,ticks,dirs)
                np.testing.assert_array_equal(values['exit'],subset.exit_ns)
                np.testing.assert_array_equal(values['reverse'],subset.flip_ns)
                np.testing.assert_allclose(values['follow'],subset.base_follow,equal_nan=True,atol=1e-5)
                np.testing.assert_allclose(values['opp'],subset.base_opp,equal_nan=True,atol=1e-5)
            parts.append(pd.DataFrame(res))
    return parts


def main():
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','date','utc_date','symbol','segment_start',
        'signal_ns','entry_ns','exit_ns','flip_ns','scale','side'])
    with np.load(RUN/'small_bricks/arrays.npz') as bank:
        np.testing.assert_array_equal(meta.origin_id,bank['origin_id'])
        for dest,field in [('base_follow','cash_follow'),('base_opp','cash_invert')]:meta[dest]=bank[field].ravel()
    c=archive.replay.source_catalog();s=pd.read_csv(OLD/'data/sessions.csv').set_index(['date','symbol'])
    allrows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,part in enumerate(pool.map(lambda item:day(item,c,s),meta.groupby('date'))):
            allrows.extend(part)
            if j%60==0:print('sessions',j+1,flush=True)
    frame=pd.concat(allrows).sort_values('origin_id').reset_index(drop=True)
    np.testing.assert_array_equal(frame.origin_id,meta.origin_id)
    frame.to_parquet(HERE/'labels.parquet',index=False)
    receipt=dict(rows=len(frame),native_original_times_and_both_cash_reproduced=len(meta),exit_clocks_usd=[2,5],
                 known={k:int(frame[f'follow_{k}'].count()) for k in [2,5]})
    (HERE/'verification.json').write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=='__main__':main()
