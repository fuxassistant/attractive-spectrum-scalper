"""Reflect complete post-decision BBO paths and reconstruct the actual Re500 executable exit."""
from pathlib import Path
import sys
import json
import argparse
import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit


HERE=Path(__file__).resolve().parent
CROSS=HERE.parent
RUN=CROSS.parent
sys.path.insert(0,str(CROSS))
from labels import archive, NS, LATENCY, OLD
from evaluate_clocks import assess,past_rates
from spectrum.features.renko import _crossings


def slots():
    m=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','signal_ns','entry_ns','utc_date',
        'date','scale','family','priority','side','symbol','segment_start','session_bucket','fold_id'])
    c=pd.read_parquet(CROSS/'labels.parquet',columns=['origin_id','exit_5','alignment_5','trigger_5','follow_5','opp_5'])
    d=m.merge(c,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    d=d.rename(columns={'follow_5':'follow','opp_5':'opp','alignment_5':'align'})
    d['base']='Re'+(100*d.scale).round().astype(int).astype(str)+'/'+d.family.str[-1]
    d['hit']=(np.maximum(d.follow,d.opp)>=1).where(d.follow.notna()).astype(float)
    d['ys']=d.follow.gt(d.opp).where(d.hit.eq(1)).astype(float)
    d=d.join(past_rates(d).p_follow.rename('past_rate'))
    d=d[d.fold_id.ge(0)].copy()
    d=d[assess.admit(d.signal_ns.to_numpy(),d.exit_5.to_numpy(),np.ones(len(d),np.int8))].copy()
    orig=pd.read_parquet(CROSS/'timer_marks.parquet')
    assert len(d)==14801 and set(d.origin_id)==set(orig.origin_id)
    d=d.merge(orig,on='origin_id',validate='one_to_one')
    for model in ['lstm','ssd']:
        p=pd.read_parquet(CROSS/'models'/f'{model}_5'/'predictions.parquet',columns=['origin_id','p_follow'])
        d=d.merge(p.rename(columns={'p_follow':model}),on='origin_id',validate='one_to_one')
    assert d[['lstm','ssd','past_rate']].notna().all().all()
    return d


@njit(cache=True)
def first_flip(change_t,change_mid,begin,deadline,mid0,step,zero,active,close,prev,side,orientation):
    for j in range(begin,len(change_t)):
        if change_t[j]>=deadline:break
        px=mid0+orientation*(change_mid[j]-mid0)
        if not active:
            if (px-zero)%step==0:active=True;close=px;prev=0
            continue
        delta=px-close
        steps=abs(delta)//step
        if steps==0:continue
        d=1 if delta>0 else -1
        if prev==-d and steps<2:continue
        close+=d*steps*step
        prev=d
        if d==-side:return change_t[j]
    return -1


def bbo(t,bid,ask,stamp,center,orientation):
    if stamp>t[-1]:return -1,-1
    k=t.searchsorted(stamp,'right')-1
    assert k>=0
    if orientation==1:return int(bid[k]),int(ask[k])
    return int(2*center-ask[k]),int(2*center-bid[k])


def cash(entry,exit,side):
    if entry[0]<0 or exit[0]<0:return np.nan,np.nan
    buy=(exit[0]-entry[1])/NS
    sell=(entry[0]-exit[1])/NS
    return (buy,sell) if side>0 else (sell,buy)


def one_segment(rows,t,bid,ask,zero):
    mid=(bid+ask)//2
    step=5*NS
    changes=np.r_[True,np.diff(mid)!=0]
    ct=t[changes];cm=mid[changes]
    exact=np.flatnonzero((cm-zero)%step==0)
    activated=int(ct[exact[0]]) if len(exact) else np.iinfo(np.int64).max
    initial=int(cm[exact[0]]) if len(exact) else 0
    if len(exact):
        packet=np.array(_crossings(cm[exact[0]:],step,2),dtype='int64')[:-1]
        qt=ct[exact[0]:][packet[:,0]];qc=packet[:,2];qd=packet[:,3]
    else:qt=qc=qd=np.array([],dtype='int64')
    output=[]
    for z in rows.itertuples():
        signal=int(z.signal_ns);fill=int(z.entry_ns);side=int(z.side)
        j=t.searchsorted(signal,'right')-1
        assert t[j]==signal and fill==signal+LATENCY
        center=int(mid[j]);previous=qt.searchsorted(signal,'right')-1
        active=signal>=activated
        close=int(qc[previous]) if previous>=0 else initial if active else 0
        prev=int(qd[previous]) if previous>=0 else 0
        assert prev*side==z.align
        if active:
            forward=side*((close+side*step*(1+(prev==-side)))-center)
            adverse=side*(center-(close-side*step*(1+(prev==side))))
            assert forward>0 and adverse>0
            geom=adverse/(adverse+forward)
        else:forward=adverse=np.nan;geom=.5
        record=dict(origin_id=z.origin_id,center=center,grid_init=active,grid_close=close if active else np.nan,
            grid_dir=prev,dist_next_follow=forward/NS,dist_next_reverse=adverse/NS,geometry=geom)
        begin=ct.searchsorted(signal,'right')
        deadline=fill+900*NS
        for orient,name in [(1,'real'),(-1,'mirror')]:
            flip=first_flip(ct,cm,begin,deadline,center,step,zero,active,close,prev,side,orient)
            liquidation=(max(flip,fill) if flip>=0 else deadline)+LATENCY
            observed=liquidation<=t[-1]
            ex=liquidation if observed else -1
            entry=bbo(t,bid,ask,fill,center,orient)
            px=bbo(t,bid,ask,liquidation,center,orient)
            follow,opp=cash(entry,px,side)
            timed=bbo(t,bid,ask,deadline+LATENCY,center,orient)
            tf,ti=cash(entry,timed,side)
            record.update({f'{name}_flip':flip,f'{name}_exit':ex,f'{name}_follow':follow,f'{name}_opp':opp,
                f'{name}_trigger':float(flip>=0) if observed else np.nan,f'{name}_timer_f':tf,f'{name}_timer_i':ti,
                f'{name}_entry_bid':entry[0],f'{name}_entry_ask':entry[1],f'{name}_exit_bid':px[0],f'{name}_exit_ask':px[1]})
        output.append(record)
    return output


def day(date,group,cat,sessions):
    lo,hi=archive.session_hours.session_bounds_ns(date)
    parts=[]
    for utc,g in group.groupby('utc_date'):
        tab=pq.read_table(Path(cat[utc][0]['market'])/'quotes.parquet',columns=archive.QCOL,
             filters=[('available_ns','>=',lo),('available_ns','<',hi)],use_threads=False)
        src={k:tab[k].to_numpy() for k in tab.column_names};keep=np.r_[np.diff(src['available_ns'])!=0,True]
        src={k:v[keep] for k,v in src.items()}
        split={src['available_ns'][i]:(i,j) for i,j in archive.runs(src)}
        for since,h in g.groupby('segment_start'):
            i,j=split[since]
            zero=int(sessions.loc[(date,h.symbol.iat[0]),'zero'])
            parts.extend(one_segment(h,src['available_ns'][i:j],src['bid_nano'][i:j],src['ask_nano'][i:j],zero))
    out=pd.DataFrame(parts).merge(group,on='origin_id',validate='one_to_one')
    assert len(out)==len(group)
    np.testing.assert_array_equal(out.real_exit,out.exit_5)
    for new,stored in [('real_follow','follow'),('real_opp','opp'),('real_trigger','trigger_5'),
                        ('real_timer_f','timer_f'),('real_timer_i','timer_i')]:
        np.testing.assert_allclose(out[new],out[stored],rtol=0.,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(out.real_timer_f,out.mirror_timer_i,rtol=0.,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(out.real_timer_i,out.mirror_timer_f,rtol=0.,atol=1e-12,equal_nan=True)
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int);args=ap.parse_args()
    cols=slots()
    cat=archive.replay.source_catalog()
    sessions=pd.read_csv(OLD/'data/sessions.csv').set_index(['date','symbol'])
    cache=HERE/'sessions';cache.mkdir(exist_ok=True)
    frames=[]
    for n,(date,g) in enumerate(cols.groupby('date')):
        if args.limit and n>=args.limit:break
        dst=cache/f'{date}.parquet'
        if dst.exists():out=pd.read_parquet(dst);np.testing.assert_array_equal(sorted(out.origin_id),sorted(g.origin_id))
        else:
            out=day(date,g,cat,sessions)
            tmp=dst.with_suffix('.tmp.parquet');out.to_parquet(tmp,index=False);tmp.replace(dst)
        frames.append(out)
        if n%25==0:print('date',date,'progress',n+1,'rows',sum(len(x) for x in frames),flush=True)
    if args.limit:return
    all_rows=pd.concat(frames,ignore_index=True).sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    assert len(all_rows)==14801 and all_rows.origin_id.is_unique
    out=HERE/'paths.parquet';all_rows.to_parquet(out,index=False)
    with out.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    (HERE/'native_verification.json').write_text(json.dumps(dict(slots=len(all_rows),dates=len(frames),
       real_exit_and_cash_matches=len(all_rows),real_known=int(all_rows.follow.notna().sum()),
       mirror_known=int(all_rows.mirror_follow.notna().sum()),timer_mirror_side_swap_exact=True,sha256=sha),indent=2))
    print('all done',len(all_rows),sha,flush=True)


if __name__=='__main__':main()
