"""Independently inspect gate-time sequence frames without opening March-April outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from spectrum.market.calendar import MarketCalendar

from .profit_verify import _flow_at, _order_for, first_observed_gate
from .verify import Checks, NS, ROOT, _native, _sha, _sources


def price_frames(file,gate,risk,side,calendar):
    raw=pq.read_table(file,columns=['available_ns','bid_nano','ask_nano','valid','epoch'],filters=[
        ('available_ns','>=',gate-96*NS),('available_ns','<=',gate)]).to_pandas()
    tm=raw.available_ns.to_numpy(); epoch=raw.epoch.to_numpy(); b=raw.bid_nano.to_numpy()/NS;a=raw.ask_nano.to_numpy()/NS
    sec,inv=np.unique(tm//NS,return_inverse=True)
    valid=raw.valid.to_numpy()&(epoch==epoch[-1])&(epoch>=0)&(b>0)&(a>b)&~calendar.closed(sec*NS)[inv]
    broken=np.flatnonzero(~valid | np.r_[False,np.diff(tm)>5*NS])
    first=0
    if len(broken):
        j=broken[-1];first=j if valid[j] else j+1
    q=gate+np.arange(-90,1)*NS;ix=tm.searchsorted(q,'right')-1;age=(q-tm[np.maximum(0,ix)])/NS
    good=(ix>=first)&(age>=0)&(age<=5);mid=(a+b)/2;values=[]
    for k in range(1,len(q)):
        j=ix[k]; prev=ix[k-1];data=[np.nan]*5
        if good[k]:
            data=[side*(mid[j]-mid[-1])/risk,side*(mid[j]-mid[prev])/risk if good[k-1] else np.nan,
                  (a[j]-b[j])/risk,np.log1p(j-prev) if good[k-1] else np.nan,age[k]]
        values.append(data)
    return np.array(values),q[1:],good[1:],epoch[np.clip(ix[1:],0,len(epoch)-1)]


def verify(out,study,gates):
    meta=json.loads((study/'tapes_complete.json').read_text());pp={d['date']:d for d in meta['days']}
    sources=_sources({'start_date':'2025-10-01','end_exclusive':'2026-03-01'}); dates=[d for d in meta['dates'] if d<'2026-03-01']
    c=Checks();calendar=MarketCalendar();sample=[]
    for date in dates:
        directory=study/'tapes'/date;rec=json.loads((directory/'receipt.json').read_text())
        c('x_identity',rec==pp[date] and _sha(directory/'x.npy')==rec['x_sha'] and _sha(directory/'meta.parquet')==rec['meta_sha'])
        c('gate_source_identity',rec['gate_file_sha']==_sha(gates/'days'/(date+'.parquet')))
        live=pd.read_parquet(directory/'meta.parquet');x=np.load(directory/'x.npy',mmap_mode='r',allow_pickle=False)
        c('no_outcomes_in_x',not any(k.startswith(('net_','reason_','status','dd_','mae_','hold_')) for k in live.columns))
        c('sequence_shape',x.shape==(len(live),90,15));c('unique_keys',~live.duplicated(meta['keys']))
        if len(live):
            c('gate_after_fill',live.gate_ns.ge(live.origin_ns+live.fill_offset));c('gate_normalization',np.all(x[:,-1,0]==0))
        if date not in ['2025-10-01','2025-12-19','2026-02-02'] or not len(live):continue
        fp=ROOT/sources[date]['features']/'features.parquet';market=ROOT/sources[date]['market']/'quotes.parquet'
        q=live.reset_index(names='source_row');q=q[q.gate_ns>=0].groupby('side').sample(3,random_state=623)
        cols=meta['keys']+['setup_px','target_px','stop_px'];y=pd.read_parquet(gates/'days'/(date+'.parquet'),columns=cols)
        for point in q.merge(y,on=meta['keys'],validate='one_to_one').itertuples(index=False):
            clock=int(point.gate_ns);oi=int(point.origin_ns);side=int(point.side);risk=float(point.risk)
            raw=_native(market,oi,calendar,0,666);truth=first_observed_gate(raw[:3],oi,_order_for(point))
            ctx=dict(date=date,gate=clock,side=side);c('first_valid_profitable_gate',truth is not None and truth['gate_ns']==clock,ctx)
            expected,clocks,valid,epochs=price_frames(market,clock,risk,side,calendar)
            actual=x[int(point.source_row)];c('raw_quote_sequence',np.isclose(actual[:,:5],expected,atol=1e-6,rtol=1e-6,equal_nan=True),ctx)
            for k in [0,14,30,44,59,73,89]:
                flow=_flow_at(fp,int(clocks[k]),side,int(epochs[k]))
                want=[flow[n] for n in meta['flow']] if valid[k] else [np.nan]*len(meta['flow'])
                c('raw_feature_known_and_epoch',np.isclose(actual[k,5:],want,equal_nan=True,atol=1e-6,rtol=1e-5),ctx)
            sample.append(ctx)
    rehearsal=study/'protocol_rehearsal'/'february_execution_v2'
    optional={}
    if (rehearsal/'freeze.json').exists():
        fr=json.loads((rehearsal/'freeze.json').read_text());opened=json.loads((rehearsal/'labels_opened.json').read_text())
        c('frozen_rehearsal',max(fr['fit_dates'])<min(fr['inner_dates']) and max(fr['training_dates'])<min(fr['evaluation_dates']) and max(fr['evaluation_dates'])<'2026-03-01')
        c('seal_and_open',_sha(rehearsal/'gated_decisions.parquet')==fr['decisions_sha'] and opened['freeze_sha']==_sha(rehearsal/'freeze.json'))
        decisions=pd.read_parquet(rehearsal/'gated_decisions.parquet');y=np.load(rehearsal/'paired_outcomes.npy',mmap_mode='r')
        c('expected_number_outcomes',y.shape[0]==len(decisions))
        meta_keys=meta['keys']+['gate_ns'];joined=pd.concat([pd.read_parquet(study/'tapes'/d/'meta.parquet',columns=meta_keys) for d in fr['evaluation_dates']],ignore_index=True)
        c('rehearsed_row_order',decisions[meta_keys].equals(joined))
        optional=dict(rehearsal_rows=len(decisions),rehearsal_days=fr['evaluation_dates'])
    result={**c.record(),'source_dates':dates,'sampled_native_gates':sample,**optional}
    out.mkdir(parents=True,exist_ok=False);(out/'sequence_independent.json').write_text(json.dumps(result,indent=2),encoding='utf8');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sequence',type=Path);p.add_argument('gates',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=verify(a.out,a.sequence,a.gates);print(json.dumps({k:v for k,v in r.items() if k not in ('source_dates','sampled_native_gates')},indent=2));raise SystemExit(r['status']!='PASS')
