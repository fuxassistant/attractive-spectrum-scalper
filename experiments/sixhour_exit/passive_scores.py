"""Separate fill quality, missed profits, and slot occupation in one-contract accounts."""
import argparse
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS
from .scores import account
from .diagnostics import conf


def ledger_stats(rows,days):
    led=account(rows).copy();calendar=pd.DataFrame(index=pd.Index(sorted(days),name='day'))
    lit=led.status.eq('filled');cancel=led.status.isin(['cancelled','post_reject'])
    led['winners']=lit&led.pnl.gt(1e-8);led['filled']=lit;led['unresolved']=led.pnl.isna()
    sums=led.groupby('day').agg(net=('pnl','sum'),unknown=('unresolved','sum'),sent=('id','size'),fills=('filled','sum'))
    calendar=calendar.join(sums).fillna(0.);calendar.net=calendar.net.where(calendar.unknown.eq(0))
    d=calendar.reset_index();d['week']=pd.to_datetime(d.day).dt.to_period('W-SUN').astype(str)
    w=d.groupby('week').agg(days=('day','size'),known=('net','count'),net=('net','sum'),sent=('sent','sum'),fills=('fills','sum'))
    w.net=w.net.where(w.days.eq(w.known));m=w[w.days.ge(3)&w.net.notna()]
    curve=np.r_[0.,led.pnl.fillna(0.).cumsum()]
    s=dict(dates=len(days),known_dates=int(d.net.count()),orders=len(led),fills=int(lit.sum()),known_fills=int((lit&led.pnl.notna()).sum()),
        cancellations=int(cancel.sum()),rejected=int(led.status.eq('post_reject').sum()),unknown=int(led.pnl.isna().sum()),
        filled_days=int(d.fills.gt(0).sum()),two_fill_days=int(d.fills.ge(2).sum()),median_fills=d.fills.median(),
        fill_rate=lit.mean(),winning_fills=int(led.winners.sum()),known_sum=d.net.sum(),full_sum=d.net.sum(min_count=len(d)),
        weeks=len(m),eligible_weeks=int(w.days.ge(3).sum()),median_week=m.net.median(),worst_week=m.net.min(),best_week=m.net.max(),
        positive_weeks=int(m.net.gt(1e-8).sum()),positive_days=int(d.net.gt(1e-8).sum()),positive_days_fraction=d.net.gt(1e-8).sum()/d.net.count(),
        worst_day=d.net.min(),dd_known_fills=(np.maximum.accumulate(curve)-curve).max(),without_best3=m.net.sort_values().iloc[:-3].sum())
    return s,led,d,w


def null_activity(rows):
    # A fill oracle is privileged. Compare market PnL on that privileged subset with random equally active choices.
    f=rows[rows.pnl.notna()&rows.market.notna()].reset_index(drop=True)
    fill=f.status.eq('filled').to_numpy();pnl=f.market.to_numpy();rng=np.random.default_rng(3001126)
    if not len(f) or not fill.any():return dict(null_n=len(f),null_fills=0)
    strata=pd.DataFrame(dict(week=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str),side=f.side,
                             wide=f.post_spread.gt(.4),far=f.signal_room.abs().gt(2.)))
    groups=[v.index.to_numpy() for _,v in strata.groupby(list(strata.columns))]
    vals=[]
    for _ in range(399):
        sampled=fill.copy()
        for ix in groups:sampled[ix]=rng.permutation(fill[ix])
        vals.append(pnl[sampled].sum())
    vals=np.asarray(vals);v=pnl[fill].sum()
    return dict(null_n=len(f),null_fills=int(fill.sum()),actual_market_filled=v,null_median=np.median(vals),
        null_low=np.quantile(vals,.025),null_high=np.quantile(vals,.975),lower_tail=(1+(vals<=v+1e-8).sum())/400)


def run(stage,source_days=None,output=None):
    src=json.loads((DEST/'protocol.json').read_text());days=src['pilot' if stage in ('pilot','sept') else 'all_dates']
    if stage=='sept':days=[d for d in days if d>='2026-09-02']
    source_days=DAYS if source_days is None else source_days
    assert all((source_days/(d+'.parquet')).exists() for d in days)
    all_data=pd.concat([pd.read_parquet(source_days/(d+'.parquet')) for d in days],ignore_index=True)
    # The frozen historical cut comes from the entire old geometry training bank, including dates outside a pilot.
    from .paths import BASE
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    scores=[];matched=[];weeks=[];daily=[];ledgers=[];proofs=[]
    for q in (.25,.75):
        selected=all_data[all_data.prob.ge(train.quantile(q))]
        for split in sorted(all_data.split.unique()):
            f=selected[selected.split.eq(split)];dates=sorted(all_data.loc[all_data.split.eq(split),'day'].unique())
            orig=f.drop_duplicates('id').assign(pnl=lambda x:x.market,end=lambda x:x.market_end,status='filled')
            base,b_ledger,b_daily,b_week=ledger_stats(orig,dates)
            scores.append(dict(stage=stage,quantile=q,split=split,depth=-1,ttl=0,**base));weeks.append(b_week.reset_index().assign(stage=stage,quantile=q,split=split,depth=-1,ttl=0))
            daily.append(b_daily.assign(stage=stage,quantile=q,split=split,depth=-1,ttl=0))
            for (depth,ttl),z in f.groupby(['depth','ttl']):
                tag=dict(stage=stage,quantile=q,split=split,depth=depth,ttl=ttl);stats,led,d,w=ledger_stats(z,dates)
                pair=pd.concat([w.net,b_week.net],axis=1,keys=['passive','market']).dropna();pair=pair[w.days.reindex(pair.index)>=3]
                delta=pair.passive-pair.market;lo,hi=conf(delta)
                scores.append(dict(**tag,**stats,paired_weeks=len(delta),paired_sum=delta.sum(min_count=1),paired_median=delta.median(),lo=lo,hi=hi))
                weeks.append(w.reset_index().assign(**tag));daily.append(d.assign(**tag))
                ledgers.append(led[['id','day','signal','arrival','fill','end','pnl','status','proof','ahead','cancel_request','cancel_effective']].assign(**tag))
                same=z.set_index('id').loc[b_ledger.id].reset_index();ok=same.pnl.notna()&same.market.notna();fills=ok&same.status.eq('filled');no=ok&~same.status.eq('filled')
                cash=float((same.loc[fills,'pnl']-same.loc[fills,'market']).sum());miss=float(-same.loc[no,'market'].sum());net=(same.loc[ok,'pnl']-same.loc[ok,'market']).sum()
                assert abs(cash+miss-net)<1e-7
                matched.append(dict(**tag,signals=len(same),known=int(ok.sum()),fills=int(fills.sum()),without_fill=int(no.sum()),
                    fill_delta=cash,missed_delta=miss,paired_total_delta=net,passive_on_fill=same.loc[fills,'pnl'].sum(),market_on_fill=same.loc[fills,'market'].sum(),
                    market_on_missed=same.loc[no,'market'].sum(),entry_improvement=(same.loc[fills,'side']*(same.loc[fills,'market_entry']-same.loc[fills,'limit'])).mean(),
                    mean_post1=same.loc[fills,'post1'].mean(),mean_post10=same.loc[fills,'post10'].mean(),market_post1=same.loc[fills,'market_post1'].mean(),
                    market_post10=same.loc[fills,'market_post10'].mean(),cancel_race=int((fills&same.fill.ge(same.cancel_request)).sum()),stale_fills=int((fills&same.exit_status.eq(3)).sum()),
                    **null_activity(same)))
                for (status,proof),h in same.groupby(['status','proof']):
                    durations=(h.loc[h.fill.ge(0),'fill']-h.loc[h.fill.ge(0),'arrival'])/1e9
                    proofs.append(dict(**tag,status=status,proof=proof,n=len(h),known=h.pnl.count(),mean_ahead=h[h.ahead.ge(0)].ahead.mean(),
                         latency_s=durations.median() if len(durations) else np.nan,post10=h.post10.mean(),net=h.pnl.sum(),violations=h.violations.sum()))
    folder=DEST/stage if output is None else output;folder.mkdir(exist_ok=True)
    pd.DataFrame(scores).to_csv(folder/'accounts.csv',index=False);pd.DataFrame(matched).to_csv(folder/'matched.csv',index=False)
    pd.concat(weeks).to_csv(folder/'weeks.csv',index=False);pd.concat(daily).to_csv(folder/'daily.csv',index=False)
    pd.DataFrame(proofs).to_csv(folder/'proofs.csv',index=False);pd.concat(ledgers).to_parquet(folder/'orders.parquet',index=False)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=('sept','pilot','full'),default='pilot');run(a.parse_args().stage)
