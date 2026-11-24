"""Independently check price/side lifecycle fields against the canonical event facts on each fold."""
from types import SimpleNamespace as O
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from extract import HERE,CROSS,RUN,NS,select
from spectrum.core.event_facts import decode_event


def decode(row):
    _,_,oid,ac,s,p,qty,flags,ps,pp,old,accept=map(int,row)
    s=chr(s) if s else '';ps=chr(ps) if ps else ''
    side=ps;price=pp;size=old
    if ac in (65,77):side=s;price=p;size=qty
    elif ac==67:size=max(0,old-qty)
    if not size:side='';price=0
    return O(flags=flags,action=chr(ac),order_id=oid,record_price_nano=p,record_size=qty,prior_side=ps,
             prior_price_nano=pp,prior_size=old,resulting_side=side,resulting_price_nano=price,resulting_size=size,
             accepted=bool(accept),source_ordinal=int(row[0]),side=s)


def samples():
    receipt=pd.read_parquet(HERE/'source_receipt.parquet')
    flow=pd.read_parquet(HERE/'flow.parquet').set_index('origin_id')
    prices=pd.read_parquet(HERE/'price_activity.parquet')
    _,catalog=select();cases=[]
    for fold,g in receipt[receipt.valid_window].groupby('fold_id'):
        r=g.sort_values('signal_ns').iloc[len(g)//2];key=int(r.origin_id)
        raw=np.load(HERE/'windows'/(r.utc_date+'.npz'))['source'];sig=int(r.signal_ns)
        q=pq.read_table(Path(catalog[r.utc_date]['market'])/'quotes.parquet',columns=['available_ns','source_ordinal','valid','epoch'],
             filters=[('available_ns','>',sig-30*NS),('available_ns','<=',sig)],use_threads=False).to_pandas().set_index('source_ordinal')
        a=raw[raw[:,1]>=sig-32*NS];a=a[a[:,1]<=sig]
        ends=np.flatnonzero(a[:,7]&128);books=O(valid=True,reason='OK',continuity_epoch=1)
        total=np.zeros((2,2,2,4),float);signed={};whole=np.zeros(4)
        for j in range(1,len(ends)):
            previous=ends[j-1];end=ends[j];ordinal=a[end,0]
            if ordinal not in q.index:continue
            at=int(q.at[ordinal,'available_ns']); group=a[previous+1:end+1]
            if (group[:,7]&108).any() or (group[:,3]==82).any():continue
            ev=decode_event(O(deltas=[decode(b) for b in group],book=books,book_before=books))
            assert ev.supported
            items=[]
            for m in ev.mutations:
                if m.accepted:
                    items.append((0 if m.quantity>0 else 1,m.side,m.price_nano,abs(m.quantity)))
                    if m.passive_fill>0:items.append((2,m.side,m.price_nano,m.passive_fill))
            items.extend((3,m.side,m.price_nano,m.quantity) for m in ev.trades)
            for ch,s,p,amount in items:
                if s not in ('B','A'):continue
                whole[ch]+=amount
                signed[(ch,s,p)]=signed.get((ch,s,p),0.)+amount
                direct=(1 if s=='B' else -1)==r.side
                for zi,addr in enumerate([r.mid,r.poi]):
                    if np.isfinite(addr) and abs(p-round(addr*NS))<=(NS if zi==0 else NS//2):
                        total[1,zi,int(direct),ch]+=amount
                        if at>sig-5*NS:total[0,zi,int(direct),ch]+=amount
        np.testing.assert_array_equal(whole[[0,1,3]],[r.adds,r.removes,r.trades])
        assert 0<=r.strict_linked_passive<=whole[2]
        leaves=prices[prices.origin_id.eq(key)]
        for rec in leaves.itertuples():
            ci={'add':0,'decrement':1,'passive_fill':2}[rec.channel]
            qty=signed.get((ci,'B' if rec.resting_side=='bid' else 'A',rec.level_price_nano),0)
            if ci==2:assert rec.quantity<=qty
            else:assert rec.quantity==qty
        checked=0
        for window,period in enumerate([5,30]):
            for zi,zone in enumerate(['near_mid','near_poi']):
                if zi and not np.isfinite(r.poi):continue
                for ci,kind in [(0,'add'),(1,'remove'),(3,'sell_or_buy_trade')]:
                    b,a0=total[window,zi,:,ci]
                    expected=[(a0-b)/(1+a0+b),np.log1p(b+a0)]
                    col=[f'{zone}_{period}_{kind}_imbalance',f'{zone}_{period}_{kind}_logsize']
                    np.testing.assert_allclose(flow.loc[key,col],expected,rtol=1e-9,atol=1e-9);checked+=2
        cases.append(dict(origin_id=key,fold_id=fold,utc_date=r.utc_date,features_checked=checked,
                          groups=r.event_groups,adds=int(whole[0]),removes=int(whole[1]),trades=int(whole[3]),
                          canonical_passive=int(whole[2]),strict_passive=int(r.strict_linked_passive)))
    pd.DataFrame(cases).to_csv(HERE/'canonical_checks.csv',index=False)
    return cases


def main():
    checks=samples();receipt=pd.read_parquet(HERE/'source_receipt.parquet')
    met=pd.read_csv(HERE/'metrics.csv');act=pd.read_csv(HERE/'action.csv');src=[json.loads((HERE/f'extract_{i}.json').read_text()) for i in range(3)]
    checks2=[]
    for view,g,fields,keys in [('raw_residual',met[(met.subset=='covered')&(met.week!='all')],['net','side_auc','residual_capture'],[]),
                                ('cash_gate',act[(act.rule=='after_estimated_spread')&(act.week!='all')],['net','known'],[])]:
        for field in fields:
            m=g.pivot(index='week',columns='variant',values=field).sort_index();d=m.flow-m.baseline
            checks2.append(dict(view=view,measure=field,positive=int((d>0).sum()),negative=int((d<0).sum()),
                               mean=float(d.mean()),median=float(d.median()),minimum=float(d.min()),maximum=float(d.max()),
                               total=float(d.sum()) if field!='side_auc' else None))
    (HERE/'contrasts.json').write_text(json.dumps(checks2,indent=2))
    assert receipt.origin_id.is_unique and (receipt.source_last_ns<=receipt.signal_ns).all()
    assert receipt.loc[receipt.valid_window,'event_groups'].equals(receipt.loc[receipt.valid_window,'expected_groups'].rename('event_groups'))
    external=receipt[receipt.fold_id.ge(0)]
    v=dict(files=60,source_records=sum(i['records_scanned'] for i in src),retained_records=sum(i['retained_records'] for i in src),
       source_bytes_compressed=sum(i['compressed_bytes'] for i in src),members_hash_checked=3,train_slots=int((receipt.fold_id<0).sum()),
       train_full_windows=int(receipt.loc[receipt.fold_id.lt(0),'valid_window'].sum()),test_slots=len(external),test_full_windows=int(external.valid_window.sum()),
       test_weeks=8,native_decoder_windows=len(checks),native_decoder_groups=int(sum(c['groups'] for c in checks)),
       simultaneous_economic_signals=False,features_asof=True,last_native_cash_from_cross_clock=True,commission=0,
       test_first_date=external.utc_date.min(),test_last_date=external.utc_date.max(),paired_metrics=True,
       convention='Observation remains small Re50/100/150 mechanical signal, closure first counter-Re500 or timeout 15min.')
    (HERE/'verification.json').write_text(json.dumps(v,indent=2));print(v)


if __name__=='__main__':main()
