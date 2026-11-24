"""Verify raw F_LAST groups, true prints and independent one-level FIFO for passive entries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource

from .quote_null_verify import reconstruct
from .verify import Checks, NS, ROOT, _sha, _sources

TICK=100_000_000
NAMES=['action','side','price','size','order_id','flags']


def raw_tape(member,capture,q,check):
    dtypes=[('action','S1'),('side','S1'),('price','<i8'),('size','<i8'),('order_id','<u8'),('flags','u1'),('ord','<i8')]
    pieces=[];lo=0;group=0;ends=q.source_ordinal.to_numpy();times=q.available_ns.to_numpy();route=capture['route']
    for block in GlbxZipMboSource(member['archive'],member['member'],block_records=262144):
        hi=lo+len(block);start=max(lo,capture['first_ordinal']);stop=min(hi,capture['last_ordinal']+1)
        if stop>start:
            pool=block[start-lo:stop-lo]
            mask=(pool['publisher_id']==route[0])&(pool['instrument_id']==route[1])&(pool['channel_id']==route[2])
            item=pool[mask];p=np.empty(len(item),dtype=dtypes);p['ord']=np.flatnonzero(mask)+start
            for col in NAMES:p[col]=item[col]
            closing=p['flags']&128!=0;n=closing.sum()
            check('native_group_ordinals',np.array_equal(p['ord'][closing],ends[group:group+n]))
            check('native_group_receipts',np.array_equal(item['ts_recv'][closing],times[group:group+n]));group+=n
            pieces.append(p)
        lo=hi
        if hi>capture['last_ordinal']:break
    tape=np.concatenate(pieces);check('native_record_count',len(tape)==capture['records'] and group==len(q))
    return tape


def fifo(raw,q_ords,q_ns,arr,expiry,side,limit_nano):
    """Track only OIDs ever seen at this price/side, their pending fills and place-time membership."""
    s=b'B' if side==1 else b'A';last_group=q_ns.searchsorted(expiry,'right');end_ord=q_ords[last_group-1]
    raw=raw[:raw['ord'].searchsorted(end_ord,'right')];qty=raw['size'];px=raw['price'];sd=raw['side'];act=raw['action'];oid=raw['order_id']
    first_ord=q_ords[q_ns.searchsorted(arr,'right')-1]+1;after=raw['ord']>=first_ord
    possible=(sd==s)&(px==limit_nano)&((act==b'A')|(act==b'M'))
    names=np.unique(oid[possible]);owner=np.isin(oid,names)
    through=after&(side*(px-limit_nano)<0)&((act==b'T')|((act==b'F')&(sd==s)))
    select=owner|through|(act==b'R')|(after&(raw['flags']&4!=0))
    indices=np.flatnonzero(select);published=q_ns[q_ords.searchsorted(raw['ord'][indices])]
    book={};live=False;initial=None
    for i,t in zip(indices,published):
        if t>arr and not live:
            live=True;initial=sum(v[0] for v in book.values())
            for v in book.values():v[2]=True
        event=act[i];id_=int(oid[i]);price=int(px[i]);size=int(qty[i]);where=price==limit_nano and sd[i]==s
        if event==b'R' or (raw['flags'][i]&4):
            if live:return 'unknown',-1,initial
            if event==b'R':book.clear();continue
        if live and through[i]:return ('through' if event==b'T' else 'worse'),int(t),initial
        old=book.get(id_)
        if event==b'T':continue
        if event==b'F':
            if old is None or not where:continue
            displayed=min(size,max(0,old[0]-old[1]));old[1]+=displayed
            if live:
                ahead=sum(v[0]-v[1] for v in book.values() if v[2]);excess=size-displayed
                if ahead<=0 and (not old[2] or excess>0):return ('refill' if old[2] else 'behind'),int(t),initial
        elif event==b'C' and old is not None:
            removed=min(old[0],size);old[0]-=removed;old[1]=max(0,old[1]-removed)
            if not old[0]:del book[id_]
        elif event==b'A':
            if where:book[id_]=[size,0,False]
        elif event==b'M':
            if where and size>0:
                keeps=old is not None and old[2] and size<=old[0]-old[1]
                book[id_]=[size,0,keeps]
            elif old is not None:del book[id_]
    if initial is None:initial=sum(v[0] for v in book.values())
    return 'expired',-1,initial


def verify(study,passive,out,dates):
    if max(dates)>='2026-03-01':raise ValueError('Pre-March audit only')
    lookup=_sources({'start_date':'2025-10-01','end_exclusive':'2026-03-01'}); config=json.loads((passive/'protocol.json').read_text())
    market_dir=ROOT/'data/derived/full_mbo_v1';members={m['key']:m for m in json.loads((market_dir/'run_config.json').read_text())['members']}
    c=Checks();tried=[];checksums={};kinds={}
    for date in dates:
        fpath=passive/'days'/(date+'.parquet'); f=pd.read_parquet(fpath); src=lookup[date]; cap=src['entry'];member=members[cap['member_key']]
        if member['key'] not in checksums:
            with ZipFile(member['archive']) as z,z.open(member['member']) as s:checksums[member['key']]=hashlib.file_digest(s,'sha256').hexdigest()
        c('raw_member_sha',checksums[member['key']]==member['sha256']==config['members'][member['key']])
        quotes=ROOT/src['market']/'quotes.parquet';c('native_quote_sha',_sha(quotes)==src['market_payloads']['quotes.parquet'])
        q=pd.read_parquet(quotes,columns=['source_ordinal','available_ns','bid_nano','ask_nano','valid','epoch'])
        raw=raw_tape(member,cap,q,c);qn=q.available_ns.to_numpy();qo=q.source_ordinal.to_numpy();bid=q.bid_nano.to_numpy();ask=q.ask_nano.to_numpy()
        _,_,_,begins,ends,_=reconstruct(q,date,'real')
        day=study/'days'/date;e=pd.read_parquet(day/'entries.parquet',columns=['entry_id','entry_status','entry_price','entry_offset_ns'])
        source=pd.read_parquet(day/'outcomes.parquet',filters=[('policy_id','=',0)],columns=['entry_id','status','net','mae','giveback','hold_s'])
        m=f[f.method=='market'].merge(source,on='entry_id',suffixes=('','_saved'),validate='one_to_one').merge(e,on='entry_id',validate='one_to_one')
        c('market_population_identity',len(m)*len(config['methods'])==len(f) and not f.duplicated(['entry_id','method']).any())
        for a,b,s in [('hard_net','net',0.),('hard_mae','mae',np.nan),('hard_giveback','giveback',np.nan),('hard_hold','hold_s',np.nan)]:
            ref=m[b].where(~m.status_saved.isin([0,3]),s);c('native_market_'+a,np.isclose(m[a],ref,equal_nan=True,rtol=0,atol=.0001))
        slots=f.merge(e,on='entry_id',validate='many_to_one');live=slots[(slots.entry_status==1)&(slots.method!='market')].copy()
        tests=[]
        for point in live.itertuples(index=False):
            dep,ttl,action=point.method.split('_')[1:];side=int(point.side);arr=point.origin_id*NS+point.entry_offset_ns
            si=qn.searchsorted(arr-100_000_000,'right')-1;ai=qn.searchsorted(arr,'right')-1;sj=begins.searchsorted(ai,'right')-1
            support=qn[ends[sj]-1];expiry=min(arr+int(ttl)*NS,point.origin_id*NS+120*NS)
            price=int((bid if side==1 else ask)[si])-side*int(dep)*100_000_000
            rejected=price>=ask[ai] if side==1 else price<=bid[ai]
            kind=point.fill_proof
            if rejected:
                c('post_only_reject_loses_rest',kind in ['post_reject','fallback_cross','fallback_unknown'])
            if kind=='post_reject':c('only_marketable_rejected',rejected)
            if kind in ['through','worse','refill','behind']:
                c('signed_resting_price',round(point.fill_px*NS)==price)
                c('placement_ttl_support',point.status==1 and not rejected and arr<point.fill_ns<=min(expiry,support))
                lo=q_ns0=qn.searchsorted(arr,'right');last=qn.searchsorted(point.fill_ns,'right')
                start_ord=qo[lo-1]+1;end_ord=qo[last-1]
                subset=raw[raw['ord'].searchsorted(start_ord):raw['ord'].searchsorted(end_ord,'right')]
                ok=(subset['action']==b'T')&(side*(subset['price']-price)<=0)&(subset['size']>0)
                c('real_routed_trade_print',np.any(ok))
                fstart=qn.searchsorted(point.fill_ns,'left');g0=qo[fstart-1]+1 if fstart else cap['first_ordinal']
                matches=raw[raw['ord'].searchsorted(g0):raw['ord'].searchsorted(end_ord,'right')]
                rside=b'B' if side==1 else b'A'
                proof=(matches['action']==b'T')&(side*(matches['price']-price)<0) if kind=='through' else ((matches['action']==b'F')&(matches['side']==rside)&
                    ((side*(matches['price']-price)<0) if kind=='worse' else (matches['price']==price)))
                c('exact_flast_proof_message',np.any(proof),dict(date=date,id=int(point.entry_id),proof=kind))
            elif kind=='fallback_cross':
                expected=(arr if rejected else expiry)+100_000_000;k=qn.searchsorted(expected,'right')-1
                c('fallback_correct_price_and_clock',point.fill_ns==expected and expected<=min(support,point.origin_id*NS+120*NS) and
                  round(point.fill_px*NS)==(ask if side==1 else bid)[k] and action=='cross')
            elif kind=='expired':c('known_expiry',point.status==0 and expiry<=support and not rejected)
            elif kind in ('unknown','fallback_unknown'):c('uncertainty',point.status==2 and not np.isfinite(point.hard_net))
            if kind in ('through','worse','behind','refill','expired') and action=='expire' and not rejected:
                tests.append((kind,side,arr,expiry,price,int(point.fill_ns),float(point.ahead),int(point.entry_id)))
        unique=[];selected=set()
        for v in tests:
            if (v[0],v[1]) not in selected:unique.append(v);selected.add((v[0],v[1]))
        for kind,side,arr,expiry,price,fill,ahead,ident in unique:
            got,when,qty=fifo(raw,qo,qn,arr,expiry,side,price)
            c('independent_queue_priority_proof',(got==kind and when==fill and qty==ahead),dict(date=date,id=ident,kind=kind,got=got,fill=fill,got_fill=when,ahead=ahead,got_ahead=qty))
            tried.append(dict(date=date,entry_id=ident,side=side,kind=kind,queue_ahead=qty))
        kinds[date]=f.fill_proof.value_counts().to_dict();del raw,q,bid,ask
    report={**c.record(),'raw_member_digests':checksums,'independent_fifo_cases':tried,'proof_population':kinds,'dates':dates}
    out.mkdir(parents=True,exist_ok=False);(out/'native_fifo_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('passive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--dates',nargs='+',default=['2025-10-01','2025-11-03']);a=p.parse_args();r=verify(a.study,a.passive,a.out,a.dates);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
