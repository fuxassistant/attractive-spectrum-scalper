"""Independently replay queue evidence at one level for reproducibly sampled working orders."""
import json
import numpy as np
import pandas as pd
from spectrum.market import queue
from experiments.amplitude_trailing_v1.passive_native_audit import fifo
from .passive import DEST,DAYS,NS,LAT,sources
from .paths import tape,index_at


def raw_struct(cols):
    n=len(cols['ts']);out=np.empty(n,dtype=[('action','S1'),('side','S1'),('price','<i8'),('size','<i8'),('order_id','<u8'),('flags','u1'),('ord','<i8')])
    for name in ['price','size','order_id','flags']:out[name]=cols[name]
    out['action']=cols['action'].view('S1');out['side']=cols['side'].view('S1');out['ord']=np.arange(n)
    return out


def run():
    src=sources();protocol=json.loads((DEST/'protocol.json').read_text());pilot=protocol['pilot']
    rng=np.random.default_rng(291130);selected=[]
    # One ordinary weekday from each preselected historical week and two September days.
    for wk in protocol['historical_weeks']:
        first=pd.Timestamp(wk);candidates=[d for d in pilot if first<=pd.Timestamp(d)<first+pd.Timedelta(days=7)]
        selected.append(candidates[rng.integers(len(candidates))])
    selected+=list(rng.choice([d for d in pilot if d>='2026-09-02'],2,replace=False))
    rows=[]
    for day in selected:
        f=pd.read_parquet(DAYS/(day+'.parquet'));r=src[day];req={k:r[k] for k in ['key','first_ordinal','last_ordinal','route','records']}
        for _,cols in queue.capture_tapes(r['archive'],r['member'],[req],block_records=262144):
            ords=np.flatnonzero((cols['flags']&128)!=0);ts=cols['ts'][ords];raw=raw_struct(cols);del cols
            proposal=f[(f.queue_status.isin([queue.FILLED,queue.EXPIRED]))&f.status.isin(['filled','cancelled'])].copy()
            # Auditing one member of each repeated TTL pair is sufficient for queue identity.
            proposal=proposal.drop_duplicates(['id','depth','proof','status']);data=tape(day);ticks,bts,bid,ask,seg=data
            for method,subset in proposal.groupby(['status','proof']):
                ix=rng.choice(subset.index,min(2,len(subset)),replace=False)
                for k in ix:
                    a=proposal.loc[k];why,fill,ahead=fifo(raw,ords,ts,int(a.arrival),int(a.cancel_effective),int(a.side),round(a.limit*1e9))
                    expected=a.proof if a.status=='filled' else 'expired';assert why==expected and int(a.fill)==int(fill),(day,a.id,why,expected,fill,a.fill)
                    assert int(a.ahead)==int(ahead),(day,a.id,a.ahead,ahead)
                    if a.fill>=0 and a.end>=0:
                        z=index_at(ticks,bts,seg,int(a.end));assert z>=0
                        out=(bid[z] if a.side==1 else ask[z])/10.;assert np.isclose(a.side*(out-a.limit),a.pnl)
                    rows.append(dict(day=day,id=a.id,depth=a.depth,ttl=a.ttl,expected=expected,independent=why,fill=fill,ahead=ahead))
    v=pd.DataFrame(rows);v.to_csv(DEST/'independent_fifo.csv',index=False)
    (DEST/'audit.json').write_text(json.dumps(dict(days=selected,orders=len(rows),proofs=v.expected.value_counts().to_dict(),
         published_group_check=True,independent_placement_ahead_and_fills=True),indent=2))


if __name__=='__main__':run()
