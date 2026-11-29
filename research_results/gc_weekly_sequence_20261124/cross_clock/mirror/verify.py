"""Rebuild selected mirrored scenarios independently by transforming the entire BBO segment."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import labels as original


def main():
    full=pd.read_parquet(HERE/'paths.parquet')
    clock_qa=[full.groupby('fold_id',group_keys=False).sample(n=1,random_state=591)]
    corner=[(~full.grid_init,'uninitialized'),(full.grid_init&full.grid_dir.eq(0),'first_packet_absent'),
            (full.mirror_flip.ge(0)&full.mirror_flip.lt(full.entry_ns),'mirror_before_fill'),
            (full.real_follow.isna()&full.mirror_follow.notna(),'only_mirror_known'),
            (full.real_follow.notna()&full.mirror_follow.isna(),'only_real_known')]
    for keep,name in corner:
        z=full.loc[keep]
        if len(z):clock_qa.append(z.sample(min(4,len(z)),random_state=289))
    subset=pd.concat(clock_qa,ignore_index=True).drop_duplicates('origin_id')
    source=original.archive.replay.source_catalog()
    sessions=pd.read_csv(original.OLD/'data/sessions.csv').set_index(['date','symbol'])
    checks=[]
    for (date,utc,start),g in subset.groupby(['date','utc_date','segment_start']):
        session_end=original.archive.session_hours.session_bounds_ns(date)[1]
        q=pq.read_table(Path(source[utc][0]['market'])/'quotes.parquet',columns=original.archive.QCOL,
          filters=[('available_ns','>=',start),('available_ns','<',session_end)],use_threads=False)
        src={k:q[k].to_numpy() for k in q.column_names};keep=np.r_[np.diff(src['available_ns'])!=0,True]
        src={k:x[keep] for k,x in src.items()}
        spans={src['available_ns'][i]:(i,j) for i,j in original.archive.runs(src)}
        i,j=spans[start];t=src['available_ns'][i:j];bid=src['bid_nano'][i:j];ask=src['ask_nano'][i:j]
        for index,row in g.iterrows():
            # A complete prefix through the signal is byte-for-byte preserved.
            # Only a quote strictly later than the decision can have flipped BBO orientation.
            after=t>row.signal_ns;c=int(row.center);zero=int(sessions.loc[(date,row.symbol),'zero'])
            ds=g.loc[[index],['signal_ns','entry_ns','side']]
            for orient in ['real','mirror']:
                bb=bid if orient=='real' else np.where(after,2*c-ask,bid)
                aa=ask if orient=='real' else np.where(after,2*c-bid,ask)
                np.testing.assert_array_equal(aa-bb,ask-bid)
                np.testing.assert_array_equal(bb[~after],bid[~after]);np.testing.assert_array_equal(aa[~after],ask[~after])
                times,dirs=original.clock(t,(bb+aa)//2,zero,5.)
                result=original.make(ds,t,bb,aa,times,dirs)
                assert result['exit'][0]==row[orient+'_exit']
                assert result['alignment'][0]==row['align']
                np.testing.assert_allclose([result['follow'][0],result['opp'][0]],
                    [row[orient+'_follow'],row[orient+'_opp']],rtol=0.,atol=1e-12,equal_nan=True)
                checks.append(dict(origin_id=row.origin_id,fold_id=row.fold_id,date=date,orient=orient,exit=result['exit'][0],
                    follow=result['follow'][0],opp=result['opp'][0],prefix_ticks=int((~after).sum()),
                    prior_direction=int(row.grid_dir),was_initialized=bool(row.grid_init)))
    pd.DataFrame(checks).to_csv(HERE/'independent_replay.csv',index=False)
    print('full-prefix and two BBO outcomes reproduced',len(checks),flush=True)


if __name__=='__main__':main()
