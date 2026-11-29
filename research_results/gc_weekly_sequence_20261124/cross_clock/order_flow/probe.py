"""Fixed 5/30-second causal price-level evidence and paired weekly residual probes."""
import json,sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from extract import HERE,CROSS,RUN,NS,select

CHANNELS=['add','remove','strict_passive_link','sell_or_buy_trade']


@njit
def facts(raw,start,signal,signal_ordinal,epoch,confirmation_ord,qt,qe,qok,center,poi,mech):
    t=raw[:,1];lo=np.searchsorted(t,start-NS);hi=np.searchsorted(t,signal,'right')
    total=np.zeros((2,2,2,4));out=np.zeros((2,4));n=0;bad=0;last_time=0;price_map=np.zeros((2,41,4))
    # Only complete F_LAST publications with actual archive BBO lineage and unchanged epoch.
    k=lo
    while k<hi:
        j=k
        while j<hi and not raw[j,7]&128:j+=1
        if j==hi:break
        oid=raw[j,0];index=np.searchsorted(confirmation_ord,oid)
        if k==lo or index==len(qt) or confirmation_ord[index]!=oid:
            k=j+1;continue
        at=qt[index]
        if at<=start or at>signal or oid>signal_ordinal:
            k=j+1;continue
        if qe[index]!=epoch or not qok[index]:
            bad+=1;k=j+1;continue
        skip=False
        for e in range(k,j+1):
            if raw[e,7]&108 or raw[e,3]==82 or raw[e,11]==0:skip=True
        if skip:
            bad+=1;k=j+1;continue
        n+=1;last_time=max(at,last_time)
        for e in range(k,j+1):
            a=raw[e];ac=a[3];s=a[4];p=a[5];size=a[6];ps=a[8];pp=a[9];prev=a[10]
            add=0;rem=0;linked=0;trade=0
            if ac==65:add=size
            elif ac==67:rem=min(size,prev)
            elif ac==77:
                if ps!=s or pp!=p:rem=prev;add=size
                else:rem=max(0,prev-size);add=max(0,size-prev)
            elif ac==84:trade=size
            if rem:
                # Conservative linkage: one precise F, one decrement for this order,
                # same resting address and known contrary aggressor T in this publication.
                decrement_count=0;fill_count=0;last_trade_side=0;last_trade_price=0;last_trade_id=0;qty=0
                for h in range(k,j+1):
                    b=raw[h];bc=b[3]
                    if bc==84:last_trade_side=b[4];last_trade_price=b[5];last_trade_id=b[2]
                    elif bc==70 and b[2]==a[2]:
                        fill_count+=1
                        fs=b[4] if b[4]==65 or b[4]==66 else b[8]
                        if last_trade_price==b[5] and last_trade_id!=b[2] and last_trade_side!=fs and last_trade_side in (65,66) and fs==ps and b[5]==pp:qty=b[6]
                    elif bc in (67,77) and b[2]==a[2]:decrement_count+=1
                if fill_count==1 and decrement_count==1:linked=min(rem,qty)
            for ch in range(4):
                if ch==0:q=add;level=p;side=s
                elif ch==1:q=rem;level=pp;side=ps
                elif ch==2:q=linked;level=pp;side=ps
                else:q=trade;level=p;side=s
                if not q or side not in (65,66):continue
                # B for a trade means aggressive purchase; B in mutation means resting bid.
                aligned=1 if (1 if side==66 else -1)==mech else 0
                out[aligned,ch]+=q
                tick=int(level//100_000_000-center//100_000_000)
                if abs(tick)<=20:price_map[aligned,tick+20,ch]+=q
                for zone in range(2):
                    address=center if zone==0 else poi
                    if address<=0 or abs(level-address)>(NS if zone==0 else NS//2):continue
                    total[1,zone,aligned,ch]+=q
                    if at>signal-5*NS:total[0,zone,aligned,ch]+=q
        k=j+1
    return total,out,price_map,n,bad,last_time


def extract_features():
    d,catalog=select();base=pd.read_parquet(CROSS/'residual/rows.parquet')
    a=np.load(CROSS/'residual/inputs.npz');np.testing.assert_array_equal(base.origin_id,a['origin_id'])
    lay=json.loads((CROSS/'residual/layout.json').read_text());static=pd.DataFrame(a['static'],columns=lay['fields'])
    base['zone_distance']=static.zone_forward_distance
    ref=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','epoch','mid'])
    d=base[base.fold_id.le(7)].merge(ref,on='origin_id',validate='one_to_one')
    banks=[];maps=[];allrows=[]
    for date,h in d.groupby('utc_date'):
        rec=catalog[date];file=HERE/'windows'/(date+'.npz')
        raw=np.load(file)['source']
        # Native order of F_LAST records and archive publication order must both be unambiguous.
        assert np.all(np.diff(raw[:,0])>0) and np.all(np.diff(raw[:,1])>=0)
        source=Path(rec['market'])/'quotes.parquet'
        q=pq.read_table(source,columns=['source_ordinal','available_ns','epoch','valid','bid_nano','ask_nano'],
                         filters=[('available_ns','>=',int(raw[0,1]-NS)),('available_ns','<=',int(raw[-1,1]+NS))],use_threads=False)
        qt=q['available_ns'].to_numpy();qe=q['epoch'].to_numpy();qo=q['source_ordinal'].to_numpy()
        qb=q['bid_nano'].to_numpy();qa=q['ask_nano'].to_numpy();ok=q['valid'].to_numpy()&(qb>0)&(qa>qb)
        assert np.all(np.diff(qo)>=0) and np.all(np.diff(qt)>=0)
        for row in h.itertuples():
            sig=int(row.signal_ns);mid=int(round(row.mid*NS));sid=int(row.side)
            poi=int(round(mid+sid*row.scale*NS*row.zone_distance)) if np.isfinite(row.zone_distance) else -1
            at=qt.searchsorted(sig,'right')-1
            assert qt[at]==sig and qe[at]==row.epoch and ok[at] and (qb[at]+qa[at])//2==mid
            te,whole,pm,n,bad,latest=facts(raw,sig-30*NS,sig,qo[at],row.epoch,qo,qt,qe,ok,mid,poi,sid)
            assert latest<=sig
            left=qt.searchsorted(sig-30*NS,'right')
            expected_groups=at-left+1
            supported=row.segment_start<=sig-30*NS and n>0 and not bad and n==expected_groups
            fs={}
            for j,span in enumerate([5,30]):
                for z,where in enumerate(['near_mid','near_poi']):
                    for c,ch in enumerate(CHANNELS):
                        aligned,against=te[j,z,1,c],te[j,z,0,c]
                        available=supported and (z==0 or poi>0)
                        fs[f'{where}_{span}_{ch}_imbalance']=(aligned-against)/(1+aligned+against) if available else np.nan
                        fs[f'{where}_{span}_{ch}_logsize']=np.log1p(aligned+against) if available else np.nan
            banks.append(dict(origin_id=row.origin_id,**fs))
            allrows.append(dict(origin_id=row.origin_id,utc_date=date,fold_id=row.fold_id,signal_ns=sig,source_last_ns=latest,
                mid=mid/NS,poi=poi/NS if poi>0 else np.nan,side=sid,valid_window=supported,event_groups=n,expected_groups=expected_groups,unsupported_groups=bad,
                adds=int(whole[:,0].sum()),removes=int(whole[:,1].sum()),strict_linked_passive=int(whole[:,2].sum()),trades=int(whole[:,3].sum())))
            for which,address in [('refill',0),('decrement',1),('passive_fill',2)]:
                si,pi=np.unravel_index(np.argmax(pm[:,:,address]),(2,41));q0=pm[si,pi,address]
                if supported and q0>0:
                    maps.append(dict(origin_id=row.origin_id,signal_ns=sig,channel=('add' if which=='refill' else which),
                        level_price_nano=(mid//100_000_000+pi-20)*100_000_000,
                        level_price=(mid//100_000_000+pi-20)*.1,resting_side='bid' if (sid if si==1 else -sid)==1 else 'ask',quantity=int(q0)))
        print(date,len(h),flush=True) if len(allrows)<80 else None
    pd.DataFrame(banks).to_parquet(HERE/'flow.parquet',index=False)
    pd.DataFrame(allrows).to_parquet(HERE/'source_receipt.parquet',index=False)
    pd.DataFrame(maps).to_parquet(HERE/'price_activity.parquet',index=False)


def probe():
    a=np.load(CROSS/'residual/inputs.npz');layout=json.loads((CROSS/'residual/layout.json').read_text())
    d=pd.read_parquet(CROSS/'residual/rows.parquet')
    np.testing.assert_array_equal(d.origin_id,a['origin_id'])
    ok=d.fold_id.le(7);d=d[ok].reset_index(drop=True)
    x0=pd.DataFrame(a['static'][ok],columns=layout['fields']);x0['prior_break']=a['prior'][ok]
    f=pd.read_parquet(HERE/'flow.parquet').set_index('origin_id').loc[d.origin_id].reset_index(drop=True)
    receipt=pd.read_parquet(HERE/'source_receipt.parquet').set_index('origin_id').loc[d.origin_id]
    valid=receipt.valid_window.to_numpy();xf=pd.concat([x0,f],axis=1)
    rng=np.random.default_rng(20151001);neg=f.copy()
    for _,group in d.groupby(['date','side','scale'],sort=True):
        i=group.index.to_numpy();neg.iloc[i]=f.iloc[rng.permutation(i)].to_numpy()
    xp=pd.concat([x0,neg],axis=1)
    # This within-day shuffle is an analysis-only negative control, not a causal tradable policy.
    pred=[];requested=[]
    for week in range(8):
        test=d.fold_id.eq(week).to_numpy();first=d.loc[test,'signal_ns'].min()
        train=(d.signal_ns < first-31*60*NS)&(d.fold_id<week)&d.paired&(d.mature_ns<first)&valid
        for variant,x in [('baseline',x0),('flow',xf),('permutation_null',xp)]:
            model=HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=7,min_samples_leaf=30,
                    learning_rate=.06,l2_regularization=4.,early_stopping=False,random_state=9173)
            y=d.residual.clip(-12,12);model.fit(x.loc[train],y[train])
            for ix,pr in zip(np.flatnonzero(test),model.predict(x.loc[test])):
                pred.append(dict(origin_id=d.origin_id.iat[ix],week=week,variant=variant,value=pr,
                    support=bool(valid[ix]),train=int(train.sum())))
    P=pd.DataFrame(pred);P.to_parquet(HERE/'predictions.parquet',index=False)
    ledger=d[['origin_id','residual','paired','real_follow','real_opp','midnull','fold_id','side','date','session_bucket','scale','confirmation','real_exit']]
    g=P.merge(ledger,on='origin_id');scores=[]
    for variant,v in g.groupby('variant'):
        for subset,k in [('all',v),('covered',v[v.support])]:
            for unit,u in [('all',k),*k.groupby('week')]:
                pair=u[u.paired&u.residual.ne(0)];p=pair.value.to_numpy();yt=pair.residual.to_numpy()
                cash=u[u.real_follow.notna()&u.real_opp.notna()].copy()
                # Independent projected effect + x-only baseline of stopping geometry learned from earlier rows.
                # For a pure directional action both use sign(predicted residual), no mirrored future values enter actions.
                follow=cash.value.ge(0);net=np.where(follow,cash.real_follow,cash.real_opp)
                seg=cash.assign(chosen=follow.astype(float)).groupby(['date','session_bucket','scale','confirmation','side']).chosen.transform('mean')
                random=seg*cash.real_follow+(1-seg)*cash.real_opp
                scores.append(dict(variant=variant,subset=subset,week=unit,eligible=len(u),known=len(cash),paired_nonflat=len(pair),
                    side_auc=roc_auc_score(yt>0,p) if len(np.unique(yt>0))==2 else np.nan,
                    residual_capture=np.sum(np.sign(np.where(p>=0,1,-1))*yt),net=net.sum(),follow_count=follow.sum(),
                    always_follow=cash.real_follow.sum(),always_invert=cash.real_opp.sum(),matched_sides=random.sum()))
    pd.DataFrame(scores).to_csv(HERE/'metrics.csv',index=False)
    print(pd.DataFrame(scores).query("week=='all'").round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        if '--rebuild' in sys.argv or not (HERE/'flow.parquet').exists():extract_features()
        probe()
