"""Replay policies fixed on the historical archive on the September capture segments."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .paths import OUT, BASE, ARMS, catalog, read_births, make_day
from .learn import run as predict
from .scores import choose, summarize
from .diagnostics import coverage, matched


def run():
    source=OUT.parent/'sixhour_forward';dest=OUT/'forward';dest.mkdir(exist_ok=True)
    dec=pd.read_parquet(source/'inputs/decisions.parquet').query("bank=='clock'")
    p=pd.read_parquet(source/'inputs/frozen_scores.parquet')[['id','geometry']].rename(columns={'geometry':'prob'})
    order=pd.read_parquet(source/'outcomes/orders.parquet').query("bank=='clock' and gap==0 and (cap==4 or cap>20)")
    fields=['id','signal','kind','clock','symbol','center','side','deadline_ns','region_history_complete']
    entries=order.merge(dec[fields],on='id',validate='many_to_one').merge(p,on='id',validate='many_to_one').assign(split='sept')
    calendar=pd.DataFrame(json.loads((source/'inputs/contract_census.json').read_text()))
    source_days=[*catalog(),*calendar.date.tolist()];births=read_births(source_days)
    # The known capture gap leaves the 21-25 September maps incomplete. Results are kept and flagged.
    days=calendar.date.sort_values(); dates=entries.groupby('day')
    with ThreadPoolExecutor(2) as pool: output=list(pool.map(lambda pair:make_day(*pair,births),dates))
    f=pd.DataFrame([record for day in output for record in day]);f.to_parquet(dest/'paths.parquet',index=False)
    history=pd.read_parquet(OUT/'paths.parquet');combined=pd.concat([history,f],ignore_index=True)
    predict(combined,dest/'predictions.parquet',['sept'])
    pred=pd.read_parquet(dest/'predictions.parquet');thresholds=pd.read_parquet(BASE/'predictions.parquet').query("split=='train' and model=='geometry'").prob
    scores=[];wk=[];summ=[]
    for cap,g in f.groupby('cap'):
        for q in (.25,.75):
            z=g[g.prob>=thresholds.quantile(q)].sort_values(['signal','id']).reset_index(drop=True)
            policies={name:choose(z,np.full(len(z),name)) for name in ARMS}
            eligible=z.distance.notna()&z.gain.gt(0)&z.contact.ge(0)
            structural=eligible&z.eff30.gt(.25)&z.move30.gt(z.spread)&z.distance.ge(z.gap)
            policies['momentum_gate']=choose(z,np.where(structural,'next','close'))
            for (variant,cadence),group in pred[pred.cap==cap].groupby(['variant','cadence']):
                a=group.set_index('id').reindex(z.id)[['pred_next','pred_trail']].fillna(-np.inf).to_numpy()
                arm=np.where(a.max(axis=1)>0,np.where(a[:,0]>=a[:,1],'next','trail'),'close')
                policies[variant+'_'+cadence]=choose(z,arm)
                if variant=='full':policies[variant+'_'+cadence+'_half']=choose(z,arm,frac=True)
            for name,table in policies.items():
                stats,ledger,weeks=summarize(table,days)
                scores.append(dict(cap=cap,quantile=q,policy=name,**stats))
                wk.append(weeks.reset_index().assign(cap=cap,quantile=q,policy=name,
                            region_history_complete=lambda t:t.week.lt('2026-09-21')))
            summ.append(dict(cap=cap,quantile=q,**coverage(matched(z),'all_sept')))
    pd.DataFrame(scores).to_csv(dest/'scores.csv',index=False)
    pd.concat(wk).to_csv(dest/'weeks.csv',index=False)
    pd.DataFrame(summ).to_csv(dest/'coverage.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
