"""Negative clock control: does the same directional forecast transfer to the same 15-min time exit?"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from labels import HERE,RUN,NS,LATENCY,archive
sys.path.insert(0,str(RUN/'small_models'))
import assess


def day(pair,cat):
    date,group=pair;low,high=archive.session_hours.session_bounds_ns(date);out=[]
    for utc,g in group.groupby('utc_date'):
        tab=pq.read_table(Path(cat[utc][0]['market'])/'quotes.parquet',columns=archive.QCOL,
            filters=[('available_ns','>=',low),('available_ns','<',high)],use_threads=False)
        src={k:tab[k].to_numpy() for k in tab.column_names};ok=np.r_[np.diff(src['available_ns'])!=0,True]
        src={k:v[ok] for k,v in src.items()};runs={src['available_ns'][i]:(i,j) for i,j in archive.runs(src)}
        for start,z in g.groupby('segment_start'):
            i,j=runs[start];t=src['available_ns'][i:j];bid=src['bid_nano'][i:j];ask=src['ask_nano'][i:j]
            enter=z.entry_ns.to_numpy();end=enter+900*NS+LATENCY;known=end<=t[-1]
            before=t.searchsorted(enter,'right')-1;after=t.searchsorted(end,'right')-1
            lo=(bid[after]-ask[before])/NS;sh=(bid[before]-ask[after])/NS
            f=np.where(known,np.where(z.side>0,lo,sh),np.nan);opp=np.where(known,np.where(z.side>0,sh,lo),np.nan)
            same=z.exit_5==end
            np.testing.assert_allclose(f[same],z.loc[same,'follow_5'],rtol=1e-7)
            np.testing.assert_allclose(opp[same],z.loc[same,'opp_5'],rtol=1e-7)
            out.append(pd.DataFrame(dict(origin_id=z.origin_id,timer_f=f,timer_i=opp,timer_known=known)))
    return out


def main():
    m=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['date','utc_date','symbol','segment_start','signal_ns','entry_ns',
              'side','priority','origin_id','fold_id'])
    ref=pd.read_parquet(HERE/'labels.parquet',columns=['origin_id','exit_5','follow_5','opp_5','trigger_5'])
    z=m[m.fold_id.ge(0)].merge(ref,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id'])
    z=z[assess.admit(z.signal_ns.to_numpy(),z.exit_5.to_numpy(),np.ones(len(z),np.int8))].copy()
    if (HERE/'timer_marks.parquet').exists():t=pd.read_parquet(HERE/'timer_marks.parquet')
    else:
        c=archive.replay.source_catalog();acc=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for part in pool.map(lambda v:day(v,c),z.groupby('date')):acc.extend(part)
        t=pd.concat(acc,ignore_index=True);t.to_parquet(HERE/'timer_marks.parquet',index=False)
    assert set(t.origin_id)==set(z.origin_id) and len(t)==14801
    s=z.merge(t,on='origin_id',validate='one_to_one');s=s[s.follow_5.notna()&s.timer_f.notna()].copy()
    outs=[]
    for arch in ['lstm','ssd']:
        pp=pd.read_parquet(HERE/'models'/f'{arch}_5'/'predictions.parquet',columns=['origin_id','p_follow'])
        g=s.merge(pp,on='origin_id',validate='one_to_one')
        both=np.maximum(g.follow_5,g.opp_5).ge(1)&np.maximum(g.timer_f,g.timer_i).ge(1)
        for ctx,group in [('all_same_entries',g),('both_opportunities',g[both]),
                         ('no_prior_close',g[g.trigger_5.eq(0)]),('large_closed_early',g[g.trigger_5.eq(1)])]:
            for name,f,i in [('coarse','follow_5','opp_5'),('fixed_time','timer_f','timer_i')]:
                p=group.p_follow.to_numpy();first=group[f];other=group[i];known_side=first.ne(other)
                y=first.gt(other).astype(int);eligible=np.maximum(first,other)>=1
                net=np.where(p>=.5,first,other);gross=np.where(p>=.5,1,-1)*(first-other)/2
                outs.append(dict(arch=arch,cohort=ctx,clock=name,rows=len(y),available=eligible.sum(),
                    auc_cash_side=assess.evaluate.auc(y[known_side].to_numpy(),p[known_side]),
                    auc_cash_side_given_opportunity=assess.evaluate.auc(y[eligible].to_numpy(),p[eligible]),
                    p_actual_follow_on_opportunity=y[eligible].mean(),chosen_follow=np.mean(p>=.5),
                    net_same_entries=net.sum(),gross=gross.sum(),always_inverse=other.sum(),
                    weighted_right=.5*(1+gross.sum()/gross.abs().sum())))
    out=pd.DataFrame(outs);out.to_csv(HERE/'timer_transfer.csv',index=False)
    print(out.query("cohort=='both_opportunities'")[['arch','clock','rows','auc_cash_side_given_opportunity','net_same_entries']].to_string(index=False))


if __name__=='__main__':main()
