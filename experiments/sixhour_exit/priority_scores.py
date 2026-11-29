"""Report same-signal and same-capital consequences of losing FIFO priority."""
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS
from .priority import ROOT
from .pending import QDIR
from .passive_scores import ledger_stats
from .paths import BASE
from .diagnostics import conf


def run():
    meta=json.loads((DEST/'protocol.json').read_text());dates=meta['all_dates']
    f=pd.concat([pd.read_parquet(ROOT/'days'/(d+'.parquet')) for d in dates],ignore_index=True)
    quotes=pd.concat([pd.read_parquet(QDIR/(d+'.parquet')) for d in dates],ignore_index=True)
    quotes['crosses_at_clock']=quotes.eligible&(quotes.away<=-quotes.spread+1e-8)
    f=f.merge(quotes[['id','method_depth','crosses_at_clock']].rename(columns={'method_depth':'depth'}),on=['id','depth'],validate='many_to_one')
    full=pd.concat([pd.read_parquet(DAYS/(d+'.parquet'),columns=['id','depth','ttl','fill','status','pnl']) for d in dates]).query('ttl==60')
    f=f.merge(full[['id','depth','fill','status','pnl']],on=['id','depth'],validate='many_to_one',suffixes=('','_original'))
    assert np.allclose(f.keep,f.pnl_original,equal_nan=True)
    assert f.keep_status.eq(f.status_original).all()
    qf=f[f.eligible&f.posted&f.status.eq('filled')&f['mode'].eq('priority_only')]
    violations=qf[~qf.status_original.eq('filled')|(qf.fill<qf.fill_original)];violations.to_csv(ROOT/'priority_diagnostics.csv',index=False)
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    stats=[];matched=[];weeks=[]
    for quantile in (.25,.75):
        tab=f[f.prob.ge(train.quantile(quantile))]
        for (split,depth,mode),z in tab.groupby(['split','depth','mode']):
            days=sorted(f.loc[f.split.eq(split),'day'].unique());old=z.assign(pnl=z.keep,end=z.keep_end,status=z.keep_status)
            os,ol,_,ow=ledger_stats(old,days);ns,nl,_,nw=ledger_stats(z,days)
            pair=pd.concat([ow.net,nw.net],axis=1,keys=['old','new']).dropna();pair=pair[ow.days.reindex(pair.index)>=3]
            total=pair.new-pair.old;lo,hi=conf(total);keys=dict(quantile=quantile,split=split,depth=depth,mode=mode)
            stats.append(dict(**keys,**ns,keep_median=os['median_week'],keep_known_sum=os['known_sum'],keep_fills=os['fills'],matched_weeks=len(total),
                 matched_sum=total.sum(min_count=1),matched_median=total.median(),lo=lo,hi=hi))
            weeks.append(nw.reset_index().assign(**keys))
            subset=z.set_index('id').loc[ol.id];h=subset[subset.eligible];ok=h.keep.notna()&h.pnl.notna()
            oldfill=h.keep_status.eq('filled');newfill=h.status.eq('filled');diff=h.pnl-h.keep
            both=h[oldfill&newfill&ok];delays=(both.fill-both.fill_original)/1e9
            matched.append(dict(**keys,initial_orders=len(ol),pending=len(h),known=int(ok.sum()),posted=int(h.posted.sum()),
                crossed_book_at_clock=int(h.crosses_at_clock.sum()),originally_fill=int((ok&oldfill).sum()),still_fill=int((ok&oldfill&newfill).sum()),lost=int((ok&oldfill&~newfill).sum()),
                added=int((ok&~oldfill&newfill).sum()),both_delta=diff[ok&oldfill&newfill].sum(),
                lost_delta=diff[ok&oldfill&~newfill].sum(),added_delta=diff[ok&~oldfill&newfill].sum(),total_delta=diff[ok].sum(),
                timing_changed=int((delays.abs()>1e-9).sum()),median_delay=delays.median(),mean_delay=delays.mean(),
                median_new_ahead=h.loc[h.posted,'new_ahead'].median(),median_old_ahead=h.loc[h.posted,'old_ahead'].median()))
    pd.DataFrame(stats).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(matched).to_csv(ROOT/'matched.csv',index=False)
    pd.concat(weeks).to_csv(ROOT/'weeks.csv',index=False)
    (ROOT/'verification.json').write_text(json.dumps(dict(dates=len(dates),rows=len(f),still_pending=int(f.eligible.sum()/2),
           virtual_replacements_filled=len(qf),priority_order_violations=len(violations),
           retained_60s_native_result_reconciled=True),indent=2))


if __name__=='__main__':run()
