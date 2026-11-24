"""Independent fair signs on each native midpoint change; antithetic whole-path pairs."""
from pathlib import Path
import hashlib
import json
import importlib.util

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit


HERE=Path(__file__).resolve().parent
module=importlib.util.spec_from_file_location('cross_mirror_native',HERE/'replay.py')
base=importlib.util.module_from_spec(module);module.loader.exec_module(base)
NS=10**9;LAT=100_000_000;STEP=5*NS;PAIRS=8


@njit(cache=True)
def simulate(t,spread,tc,pm,signal,enter,side,center,active,close,prev,zero,oid):
    deadline=enter+900*NS;timer=deadline+LAT
    assert timer<=t[-1]
    start=np.searchsorted(tc,signal,'right')-1;stop=np.searchsorted(tc,timer,'right')
    ct=tc[start:stop];raw=pm[start:stop]
    idx_fill=np.searchsorted(ct,enter,'right')-1
    a=np.searchsorted(t,enter,'right')-1
    z=np.searchsorted(t,timer,'right')-1
    n=len(raw);curve=np.empty(n,np.int64);curve[0]=center
    arr=np.empty((PAIRS*2,6),np.float64)
    for k in range(PAIRS):
        seed=((oid+11)*104729+(k+1)*1301081+6262)%4294967295
        np.random.seed(seed)
        for j in range(1,n):
            jump=abs(raw[j]-raw[j-1])
            curve[j]=curve[j-1]+(jump if np.random.randint(2) else -jump)
        for m in range(2):
            sign=1 if m==0 else -1
            on=active;lev=close;direction=prev;flip=-1
            for j in range(1,n):
                if ct[j]>=deadline:break
                px=center+sign*(curve[j]-center)
                if not on:
                    if (px-zero)%STEP==0:on=True;lev=px;direction=0
                    continue
                delta=px-lev;count=abs(delta)//STEP
                if not count:continue
                d=1 if delta>0 else -1
                if direction==-d and count<2:continue
                lev+=d*count*STEP;direction=d
                if direction==-side:
                    flip=ct[j];break
            ex=(max(flip,enter) if flip>=0 else deadline)+LAT
            ix=np.searchsorted(ct,ex,'right')-1
            b=np.searchsorted(t,ex,'right')-1
            # All changes are in units of half ticks, with the original parity at
            # each quote; reflecting an increment changes price by an integer tick.
            gross=side*sign*(curve[ix]-curve[idx_fill])/NS
            cost=(spread[a]+spread[b])/(2*NS)
            timer_gross=side*sign*(curve[-1]-curve[idx_fill])/NS
            timer_cost=(spread[a]+spread[z])/(2*NS)
            out=2*k+m
            arr[out,0]=gross-cost;arr[out,1]=-gross-cost
            arr[out,2]=timer_gross-timer_cost;arr[out,3]=-timer_gross-timer_cost
            arr[out,4]=(ex-enter)/NS;arr[out,5]=1.0 if flip>=0 else 0.0
        assert arr[2*k,2]==arr[2*k+1,3] and arr[2*k,3]==arr[2*k+1,2]
    return arr


def day(date,frame,catalog,sess,side_multiplier=1):
    parts=[];ids=[]
    lo,hi=base.archive.session_hours.session_bounds_ns(date)
    for utc,group in frame.groupby('utc_date'):
        q=pq.read_table(Path(catalog[utc][0]['market'])/'quotes.parquet',columns=base.archive.QCOL,
            filters=[('available_ns','>=',lo),('available_ns','<',hi)],use_threads=False)
        cols={c:q[c].to_numpy() for c in q.column_names}; unique=np.r_[np.diff(cols['available_ns'])!=0,True]
        cols={c:x[unique] for c,x in cols.items()}
        runs={cols['available_ns'][i]:(i,j) for i,j in base.archive.runs(cols)}
        for span,rows in group.groupby('segment_start'):
            i,j=runs[span]
            t=cols['available_ns'][i:j];bb=cols['bid_nano'][i:j];aa=cols['ask_nano'][i:j]
            md=(bb+aa)//2;spread=aa-bb;changed=np.r_[True,np.diff(md)!=0]
            ct=t[changed];cm=md[changed]
            for z in rows.itertuples():
                zero=int(sess.loc[(date,z.symbol),'zero'])
                vx=simulate(t,spread,ct,cm,int(z.signal_ns),int(z.entry_ns),side_multiplier*int(z.side),int(z.center),
                    bool(z.grid_init),int(z.grid_close) if z.grid_init else 0,int(z.grid_dir),zero,int(z.origin_id))
                parts.append(vx);ids.append(z.origin_id)
    out=pd.DataFrame(np.concatenate(parts),columns=['f','i','timerf','timeri','duration','trigger'])
    out['origin_id']=np.repeat(ids,PAIRS*2)
    out['draw']=np.tile(np.repeat(np.arange(PAIRS),2),len(ids));out['orientation']=np.tile([1,-1],len(out)//2)
    return out


def main():
    from mirror_stats import measure,block_weights,add_analytical_priors,PRIOR
    d=add_analytical_priors(pd.read_parquet(HERE/'paths.parquet'));d=d[d.real_timer_f.notna()].copy()
    cat=base.archive.replay.source_catalog();sess=pd.read_csv(base.OLD/'data/sessions.csv').set_index(['date','symbol'])
    store=HERE/'fair_sessions';store.mkdir(exist_ok=True)
    fs=[]
    for n,(date,g) in enumerate(d.groupby('date')):
        dst=store/f'{date}.parquet'
        if dst.exists():out=pd.read_parquet(dst)
        else:
            out=day(date,g,cat,sess)
            tmp=dst.with_suffix('.tmp.parquet');out.to_parquet(tmp,index=False);tmp.replace(dst)
        assert len(out)==len(g)*PAIRS*2 and set(out.origin_id)==set(g.origin_id)
        fs.append(out)
        if n%40==0:print(date,n+1,flush=True)
    f=pd.concat(fs,ignore_index=True).merge(d[['origin_id','fold_id',*PRIOR]],on='origin_id',validate='many_to_one')
    assert not f.duplicated(['origin_id','draw','orientation']).any()
    f.to_parquet(HERE/'fair_paths.parquet',index=False)
    w=block_weights();items=[];replicates=[]
    for kind in ['coarse','timer']:
        sub=f if kind=='coarse' else f.drop(columns=['f','i']).rename(columns={'timerf':'f','timeri':'i'})
        out,_=measure(sub,'fair_'+kind,w,2*PAIRS);items.extend(out)
        if kind=='timer':
            for r in out:
                np.testing.assert_allclose(r['auc'],.5,atol=1e-12);np.testing.assert_allclose(r['gross'],0.,atol=1e-8)
        if kind=='coarse':
            for k,v in sub.groupby('draw'):
                a,_=measure(v,'fair_coarse',w,2)
                replicates.extend(dict(draw=k,model=row['model'],auc=row['auc'],net=row['net'],gross=row['gross']) for row in a)
    pd.DataFrame(items).to_csv(HERE/'fair_outcomes.csv',index=False)
    pd.DataFrame(replicates).to_csv(HERE/'fair_draws.csv',index=False)
    sizes=[]
    for model in ['lstm','ssd','geometry','past_rate']:
        action=np.where(f[model]>=.5,1,-1);gross=action*(f.f-f.i)/2;spread=-(f.f+f.i)/2
        for name,pnl in [('mid',gross),('net',gross-spread)]:
            sizes.append(dict(score=model,target=name,paths=len(pnl),choose_inverse=(action<0).mean(),
                win=pnl.gt(0).mean(),mean_win=pnl[pnl>0].mean(),mean_loss=pnl[pnl<0].mean(),
                zero=pnl.eq(0).mean(),mean=pnl.mean()))
    pd.DataFrame(sizes).to_csv(HERE/'fair_win_loss.csv',index=False)
    print(pd.DataFrame(items).query("model in ['lstm','ssd','geometry']")[['cohort','model','auc','gross','net']].to_string(index=False))


if __name__=='__main__':main()
