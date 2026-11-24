"""Independently reproduce all six exit clocks and executable cash for stratified sample."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from native_actions import HERE,RUN,NS,historical,data


def main():
    d=data().merge(pd.read_parquet(HERE/'native_actions.parquet'),on='origin_id',validate='one_to_one')
    old=pd.read_parquet(RUN.parent/'gc_session_trend_20261124/data/opportunities.parquet',columns=['origin_id','segment_start'])
    d=d.merge(old,on='origin_id',validate='one_to_one')
    d['has_target']=d.target.gt(0)
    d['known']=d.cash_base.notna()
    sample=pd.concat([g.sample(min(2,len(g)),random_state=973)
                      for _,g in d.groupby(['act','side','scale','has_target','known'])])
    cat=historical.archive.replay.source_catalog()
    for (date,utc),g in sample.groupby(['date','utc_date']):
        low,high=historical.archive.session_hours.session_bounds_ns(date)
        tab=pq.read_table(Path(cat[utc][0]['market'])/'quotes.parquet',columns=historical.archive.QCOL,
                       filters=[('available_ns','>=',low),('available_ns','<',high)])
        book={c:tab[c].to_numpy() for c in historical.archive.QCOL}
        uniq=np.r_[np.diff(book['available_ns'])!=0,True]
        book={c:a[uniq] for c,a in book.items()}
        seg={book['available_ns'][i]:(i,j) for i,j in historical.archive.runs(book)}
        for p in g.itertuples():
            i,j=seg[p.segment_start]
            t=book['available_ns'][i:j]
            long=p.side*p.act==1
            pay=book['ask_nano' if long else 'bid_nano'][i:j].astype(np.int64)
            liquidation=book['bid_nano' if long else 'ask_nano'][i:j].astype(np.int64)
            sign=1 if long else -1
            first=np.searchsorted(t,p.entry_ns,side='right')-1
            until=p.exit_ns-NS//10 if p.exit_ns>=0 else t[-1]
            stop=t.searchsorted(until,side='right')
            net=sign*(liquidation[first:stop]-pay[first]);peak=np.maximum.accumulate(net)
            target=int(round(p.target*NS))
            crossings={'base':np.zeros(len(net),bool),'take4':net>=4*NS,'stop2':net<=-2*NS,
                'lock2':(peak>=2*NS)&(net<=0),'lock4':(peak>=4*NS)&(net<=NS),
                'level':(target>0)&(sign*(liquidation[first:stop]-target)>=0)}
            for name,flags in crossings.items():
                idx=np.flatnonzero(flags)
                close=max(t[first+idx[0]],p.entry_ns)+NS//10 if len(idx) else p.exit_ns
                if close>t[-1]:close=-1
                assert close==getattr(p,'exit_'+name),(p.origin_id,name,close)
                value=sign*(liquidation[t.searchsorted(close,'right')-1]-pay[first])/NS if close>=0 else np.nan
                np.testing.assert_allclose(value,getattr(p,'cash_'+name),equal_nan=True,atol=1e-7)
    records=[]
    for label,mask in [('loss_avoided',d.cash_base.le(-2)&d.cash_lock2.ge(0)),
                       ('winner_cut',d.cash_base.ge(4)&d.cash_lock2.le(0)),
                       ('close_before_gap',d.cash_base.isna()&d.cash_lock2.notna())]:
        examples=d[mask].sort_values('signal_ns').head(1).copy()
        examples['case']=label
        records.append(examples[['case','date','origin_id','base','side','act','signal_ns','entry_ns',
                                 'peak','cash_base','exit_base','cash_lock2','exit_lock2']])
    pd.concat(records).to_csv(HERE/'examples.csv',index=False)
    (HERE/'verification.json').write_text(json.dumps(dict(paths=len(sample),arms=6,clocks_checked=6*len(sample),
        methods='Numba streaming triggers vs sliced integer-nano trajectories',all_proposals=2500),indent=2))


if __name__=='__main__':main()
