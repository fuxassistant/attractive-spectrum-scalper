"""Exact intra-position executable drawdowns and time below cost on selected entries."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from native_actions import HERE,RUN,NS,historical,data
from account import allocate,release,evaluate


def trace(t,bid,ask,entry,end,side):
    stop=end if end>=0 else t[-1]
    first=t.searchsorted(entry,'right')-1;last=t.searchsorted(stop,'right')-1
    assert 0<=first<=last and stop>=entry
    px=ask[first] if side==1 else bid[first]
    marks=side*((bid if side==1 else ask)[first:last+1]-px)/NS
    times=t[first:last+1].copy();times[0]=entry
    weights=np.diff(np.r_[times,stop])/NS
    all_marks=np.r_[0.,marks]
    all_times=np.r_[entry,times]
    dd=np.maximum.accumulate(all_marks)-all_marks
    bottom=int(dd.argmax());top=int(all_marks[:bottom+1].argmax())
    return dict(last=float(marks[-1]),mfe=all_marks.max(),mae=-all_marks.min(),
                mfe_ns=int(all_times[all_marks.argmax()]),mae_ns=int(all_times[all_marks.argmin()]),
                dd=dd[bottom],peak_ns=int(all_times[top]),trough_ns=int(all_times[bottom]),
                under_seconds=float(weights[marks<0].sum()),duration=float(weights.sum()))


def day(pair,catalog):
    date,g=pair
    low,high=historical.archive.session_hours.session_bounds_ns(date)
    out=[]
    for utc,part in g.groupby('utc_date'):
        tab=pq.read_table(Path(catalog[utc][0]['market'])/'quotes.parquet',columns=historical.archive.QCOL,
                          filters=[('available_ns','>=',low),('available_ns','<',high)])
        src={k:tab[k].to_numpy() for k in historical.archive.QCOL}
        unique=np.r_[np.diff(src['available_ns'])!=0,True]
        src={k:v[unique] for k,v in src.items()}
        spans={src['available_ns'][i]:(i,j) for i,j in historical.archive.runs(src)}
        for start,batch in part.groupby('segment_start'):
            i,j=spans[start]
            book=[src[k][i:j] for k in ('available_ns','bid_nano','ask_nano')]
            for p in batch.itertuples():
                result=trace(*book,p.entry_ns,p.exit_ns,p.side*p.act)
                if p.exit_ns>=0:assert np.isclose(result['last'],p.forward,atol=1e-8)
                out.append(dict(origin_id=p.origin_id,**result))
    return out


def account_dd(g):
    equity=0.;high=0.;worst=0.;peak_time=g.entry_ns.iat[0];times=(peak_time,peak_time)
    for row in g.itertuples():
        cross=high-(equity-row.mae)
        if cross>worst:worst=cross;times=(peak_time,row.mae_ns)
        if row.dd>worst:worst=row.dd;times=(row.peak_ns,row.trough_ns)
        if equity+row.mfe>high:high=equity+row.mfe;peak_time=row.mfe_ns
        equity+=row.last
    return worst,*times


def main():
    d=allocate(data())
    old=pd.read_parquet(RUN.parent/'gc_session_trend_20261124/data/opportunities.parquet',columns=['origin_id','segment_start'])
    d=d.merge(old,on='origin_id',validate='one_to_one')
    records=[];cat=historical.archive.replay.source_catalog()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r in pool.map(lambda p:day(p,cat),d.groupby('date')):records.extend(r)
    path=pd.DataFrame(records);assert len(path)==2500
    path.to_parquet(HERE/'equity_paths.parquet',index=False)
    d=d.merge(path,on='origin_id',validate='one_to_one')
    results=[]
    for rule in ['original','context_threshold']:
        g=d[release.queue(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),d[rule].to_numpy())].copy()
        known=g[g.forward.notna()]
        unknown=g[g.forward.isna()]
        mdd,top,bottom=account_dd(known)
        cl=evaluate.max_dd(known['last'].to_numpy())
        assert mdd>=cl-1e-7
        # Each supported segment restarts at zero if the previous trade lacks a terminal mark.
        groups=g.forward.isna().cumsum()
        block_dd=max(account_dd(z)[0] for _,z in g[g.forward.notna()].groupby(groups))
        winning=known[known['last']>0]
        results.append(dict(rule=rule,known=len(known),unknown=len(unknown),net=known['last'].sum(),
             dd_on_closes=cl,dd_within_quotes=mdd,drawdown_peak=pd.Timestamp(top,tz='UTC').isoformat(),
             drawdown_trough=pd.Timestamp(bottom,tz='UTC').isoformat(),worst_contiguous_known_block_dd=block_dd,
             open_hours=known.duration.sum()/3600,underwater_hours=known.under_seconds.sum()/3600,
             time_underwater_fraction=known.under_seconds.sum()/known.duration.sum(),
             worst_adverse_mark=known.mae.max(),median_mae=known.mae.median(),p90_mae=known.mae.quantile(.90),
             winners=len(winning),winners_under_2=winning.mae.ge(2).sum(),winners_under_4=winning.mae.ge(4).sum(),
             winners_under_2_share=winning.mae.ge(2).mean(),winners_under_4_share=winning.mae.ge(4).mean(),
             unknown_last_visible_sum=unknown['last'].sum(),unknown_prefix_max_adverse=unknown.mae.max()))
    out=pd.DataFrame(results);out.to_csv(HERE/'equity_risk.csv',index=False)
    print(out[['rule','known','dd_on_closes','dd_within_quotes','time_underwater_fraction','winners_under_2_share']].to_string(index=False),flush=True)


if __name__=='__main__':main()
