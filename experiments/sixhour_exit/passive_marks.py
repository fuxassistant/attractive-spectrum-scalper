"""Liquidity-taking counterfactual after observing a confirmed passive fill."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .passive import DEST,DAYS,LAT,NS,tape,index_at,exit_after_fill
from .scores import account


def one(day):
    d=pd.read_parquet(DAYS/(day+'.parquet'));p=d[d.status.eq('filled')].drop_duplicates(['id','fill','limit'])
    if p.empty:return []
    data=tape(day);raw,t,b,a,seg=data;rows=[]
    for r in p.itertuples():
        when=r.fill+LAT;i=index_at(raw,t,seg,r.fill);j=index_at(raw,t,seg,when)
        entry_discount=r.side*(r.market_entry-r.limit)
        original,old_end,old_why=exit_after_fill(data,r.fill,r.limit,r.side,r.center,r.deadline,0<=r.first_contact<=r.fill,4.-entry_discount)
        paid=cash=np.nan;end=-1
        if min(i,j)>=0 and seg[j]==seg[i] and when<r.deadline:
            paid=(a[j] if r.side==1 else b[j])/10.;stale=0<=r.first_contact<=when
            cash,end,why=exit_after_fill(data,when,paid,r.side,r.center,r.deadline,stale)
        rows.append(dict(id=r.id,day=day,fill=r.fill,limit=r.limit,cross_px=paid,cross_pnl=cash,passive_pnl=r.pnl,
                         improvement=r.side*(paid-r.limit),known=np.isfinite(cash)&np.isfinite(r.pnl),exit_ns=end,
                         initial_discount=entry_discount,old_stop_net=original,old_stop_end=old_end,old_stop_why=old_why))
    return rows


def run(stage,reuse=False):
    meta=json.loads((DEST/'protocol.json').read_text());days=meta['pilot' if stage=='pilot' else 'all_dates'];folder=DEST/stage;folder.mkdir(exist_ok=True)
    if reuse:fills=pd.read_parquet(folder/'after_fill.parquet')
    else:
        with ThreadPoolExecutor(2) as pool:allrows=[r for part in pool.map(one,days) for r in part]
        fills=pd.DataFrame(allrows);fills['old_stop_end']=fills.old_stop_end.astype('Int64');fills.to_parquet(folder/'after_fill.parquet',index=False)
    from .paths import BASE
    threshold=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    all_dec=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in days],ignore_index=True);all_dec=all_dec[all_dec.prob>=threshold]
    from .passive_scores import ledger_stats
    res=[];stops=[]
    for (split,depth,ttl),g in all_dec.groupby(['split','depth','ttl']):
        led=account(g);z=led[led.status.eq('filled')].merge(fills,how='left',on=['id','day','limit','fill'],validate='one_to_one')
        known=z[z.known.eq(True)];res.append(dict(split=split,depth=depth,ttl=ttl,fills=len(z),known=len(known),
             mean_aggressive_penalty=known.improvement.mean(),market_at_signal_pnl=known.market.sum(),passive_pnl=known.pnl.sum(),
             cross_on_proof_pnl=known.cross_pnl.sum(),increment_vs_cross=(known.pnl-known.cross_pnl).sum()))
        with_stop=g.merge(fills[['id','fill','limit','old_stop_net','old_stop_end','initial_discount']],on=['id','fill','limit'],how='left',validate='many_to_one')
        filled=with_stop.status.eq('filled');with_stop['pnl']=with_stop.pnl.where(~filled,with_stop.old_stop_net)
        with_stop['end']=with_stop.end.where(~filled,with_stop.old_stop_end.fillna(-1)).astype('int64')
        # Include archive dates where no geometry-filtered signals survived admission.
        calendar_dates=[d for d in meta['pilot' if stage=='pilot' else 'all_dates'] if ('train' if d<'2026-04-01' else 'cal' if d<'2026-06-01' else 'test' if d<='2026-09-01' else 'sept')==split]
        original,_,_,_=ledger_stats(g,calendar_dates);adjusted,_,_,_=ledger_stats(with_stop,calendar_dates)
        done=z[z.pnl.notna()&z.market.notna()];stops.append(dict(split=split,depth=depth,ttl=ttl,matched_fills=len(done),
                 discount_sum=done.initial_discount.sum(),actual_fill_increment=(done.pnl-done.market).sum(),
                 exit_path_increment=(done.pnl-done.market-done.initial_discount).sum(),filled_after_market_exit=int(done.fill.gt(done.market_end).sum()),
                 original_absolute_stop_increment=(done.old_stop_net-done.pnl).sum(),own_stop_weekly_median=original['median_week'],
                 same_stop_weekly_median=adjusted['median_week'],own_stop_known_total=original['known_sum'],same_stop_known_total=adjusted['known_sum']))
    pd.DataFrame(res).to_csv(folder/'after_fill.csv',index=False)
    pd.DataFrame(stops).to_csv(folder/'same_absolute_stop.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',default='pilot',choices=('pilot','full'));ap.add_argument('--reuse',action='store_true')
    args=ap.parse_args();run(args.stage,args.reuse)
