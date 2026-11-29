"""Independent representative fills and Re500 stopping events for each of the four issued actions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent;SIDE=HERE.parent;CROSS=SIDE.parent;RUN=CROSS.parent
sys.path.insert(0,str(CROSS));import labels
sys.path.insert(0,str(SIDE));from evaluate_actions import get_data,assess


def main():
    d=get_data();s=d.signal_ns.to_numpy();old=d.exit_5.to_numpy();own=d.exit_inv.to_numpy()
    reserve=np.maximum(np.where(old>=0,old,s+901*10**9),np.where(own>=0,own,s+901*10**9))
    d=d[assess.admit(s,reserve,np.ones(len(s),bool))].copy()
    d=d[d.inverse.notna()&d.follow_5.notna()]
    calls=pd.read_parquet(HERE/'issued_actions.parquet',columns=['origin_id','lstm_equal_voluntary','ssd_equal_voluntary'])
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','date','utc_date','symbol','segment_start'])
    d=d.merge(calls,on='origin_id',validate='1:1').merge(meta,on='origin_id',validate='1:1')
    sessions=pd.read_csv(labels.OLD/'data/sessions.csv').set_index(['date','symbol']);cat=labels.archive.replay.source_catalog()
    rows=[]
    for arch in ['lstm','ssd']:
        pred=pd.read_parquet(HERE/arch/'predictions.parquet').set_index('origin_id')
        for action in range(4):
            options=d[d[arch+'_equal_voluntary']==action].sort_values('signal_ns');r=options.iloc[len(options)//2]
            upper=min(max(r.exit_5,r.exit_inv)+5*10**9,labels.archive.session_hours.session_bounds_ns(r.date)[1]);lower=r.segment_start
            tab=pq.read_table(Path(cat[r.utc_date][0]['market'])/'quotes.parquet',columns=labels.archive.QCOL,
                filters=[('available_ns','>=',int(lower)),('available_ns','<=',int(upper))],use_threads=False)
            quotes={k:tab[k].to_numpy() for k in tab.column_names};keep=np.r_[np.diff(quotes['available_ns'])!=0,True]
            quotes={k:x[keep] for k,x in quotes.items()}
            a,b=next((a,b) for a,b in labels.archive.runs(quotes) if quotes['available_ns'][a]==lower)
            t=quotes['available_ns'][a:b];bb=quotes['bid_nano'][a:b];aa=quotes['ask_nano'][a:b]
            ticks,dr=labels.clock(t,(bb+aa)//2,int(sessions.loc[(r.date,r.symbol),'zero']),5.)
            def leg(side):
                ix=np.flatnonzero((ticks>r.signal_ns)&(dr==-side));flip=ticks[ix[0]] if len(ix) else -1
                timer=r.entry_ns+900*10**9;end=(max(flip,r.entry_ns) if 0<=flip<timer else timer)+100_000_000
                en=t.searchsorted(r.entry_ns,'right')-1;ex=t.searchsorted(end,'right')-1
                assert 0<=en<=ex and end<=t[-1]
                buy=(bb[ex]-aa[en])/1e9;sell=(bb[en]-aa[ex])/1e9
                return int(end),buy if side==1 else sell,sell if side==1 else buy
            e,f,i=leg(r.side);ei,fi,_=leg(-r.side)
            assert e==r.exit_5 and ei==r.exit_inv
            np.testing.assert_allclose([f,i,fi],[r.follow_5,r.opp_5,r.inverse],atol=1e-10)
            chosen=[f,i,fi,0.][action];saved=max(-f,0)-max(-chosen,0);gain=max(chosen,0)-max(f,0)
            vals=pred.loc[r.origin_id];nm=['follow','inverse_original','inverse_own','wait'][action]
            rows.append(dict(model=arch,action=nm,origin_id=r.origin_id,date=r.date,utc=pd.Timestamp(r.signal_ns,unit='ns',tz='UTC').isoformat(),
                local_support=len(options),original_side=r.side,entry_ns=r.entry_ns,exit_follow=e,exit_inverse=ei,
                follow=f,inverse_original=i,inverse_own=fi,chosen=chosen,saved_loss=saved,gain_change=gain,
                forecast_saved=0. if action==0 else vals[nm+'_saved'],forecast_gain=0. if action==0 else vals[nm+'_gain']))
    pd.DataFrame(rows).to_csv(HERE/'native_examples.csv',index=False)
    print('eight complete causal selections and all 24 executable alternatives reconciled')


if __name__=='__main__':main()
