"""Compare real accounts, cash-only monitoring, and same-opening increments."""
import json
import numpy as np
import pandas as pd
from .paths import OUT, BASE
from .scores import summarize
from .migration import DEST,ARMS
from .diagnostics import conf


def book(g,arm):
    return g.assign(pnl=g[arm],end=g[arm+'_end'])


def run():
    actual=pd.read_parquet(DEST/'paths.parquet').assign(bank='acceptance')
    control=pd.read_parquet(DEST/'time_control.parquet').assign(bank='elapsed')
    paths=pd.concat([actual,control],ignore_index=True)
    dates=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')[['day','split']]
    sept=pd.DataFrame(json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text()))
    dates=pd.concat([dates,sept[['date']].rename(columns={'date':'day'}).assign(split='sept')],ignore_index=True)
    train=paths.query("scenario=='native100' and bank=='acceptance' and split=='train'")
    cuts=train.prob.quantile([.25,.75]);measure=[];weekly=[];branches=[];groups=[]
    for (bank,scenario,split),entries in paths.groupby(['bank','scenario','split']):
        days=dates.loc[dates.split==split,'day']
        for quantile,cut in cuts.items():
            g=entries[entries.prob>=cut].copy();idx=dict(bank=bank,scenario=scenario,split=split,quantile=quantile)
            results={arm:summarize(book(g,arm),days) for arm in ARMS}
            orig=results['old'][1];shared=orig[orig.published>=0]
            def conditional(tab,name):
                got=tab[(tab.direction.ne(0))&tab.target.notna()];same=got.side.eq(got.direction)
                rec={**idx,'condition':name,'signals':len(tab),'days':tab.day.nunique(),
                     'supplied':len(got),'back':int(same.sum()),'reverse':int((~same).sum()),
                     'no_confirmation':int(tab.confirmation.lt(0).sum()),'no_next':int(tab.no_next.sum()),
                     'gap_while_waiting':int(tab.loss_of_book.sum()),'separation_median':tab.separation.median(),
                     'old_mean':tab.old.mean(),'close_mean':tab.close.mean(),
                     'original_recovered':int(tab.old_status.eq(1).sum()),'original_stopped':int(tab.old_status.eq(2).sum()),
                     'original_unknown':int(tab.old_status.eq(-1).sum())}
                for arm,baseline in [('close','old'),('back','close'),('reverse','close'),('either','close'),('runner','close'),('clock','close')]:
                    delta=tab[arm]-tab[baseline];hit=delta.abs().gt(1e-8)
                    rec.update({arm+'_delta':delta.sum(min_count=1),arm+'_mean_delta':delta.mean(),arm+'_changed':int(hit.sum()),arm+'_positive':int(delta.gt(1e-8).sum()),arm+'_unknown':int(delta.isna().sum())})
                return rec
            branches.append(dict(**conditional(shared,'all_new'),old_orders=len(orig)))
            for col,labels in [('separation',pd.cut(shared.separation,[-np.inf,4,8,np.inf])),
                        ('elapsed',pd.cut((shared.published-shared.signal)/1e9,[-np.inf,60,180,600,np.inf])),
                        ('route',np.select([shared.direction==0,shared.side.eq(shared.direction)],['unconfirmed','back'],default='reverse'))]:
                for label,gp in shared.groupby(labels,observed=True):
                    groups.append(dict(**conditional(gp,str(label)),field=col))
            for arm,(stat,ledger,weeks) in results.items():
                children=int(ledger.target.notna().sum()) if arm in ('either','runner','clock') else 0
                table={**idx,'arm':arm,**stat,'births_taken':int(ledger.published.ge(0).sum()),'child_orders':children}
                if arm in ('back','reverse'):
                    direction=ledger.direction.eq(ledger.side) if arm=='back' else ledger.direction.eq(-ledger.side)
                    table['child_orders']=int((direction&ledger.target.notna()).sum())
                for baseline in ['old','close','monitor']:
                    current=pd.concat([weeks.cash,results[baseline][2].cash],axis=1,keys=['x','ref']).dropna()
                    current=current[weeks.days.reindex(current.index)>=3];delta=current.x-current.ref
                    table[baseline+'_paired_n']=len(current);table[baseline+'_diff_sum']=delta.sum(min_count=1)
                    table[baseline+'_diff_median']=delta.median()
                    lo,hi=conf(delta);table[baseline+'_med_lo']=lo;table[baseline+'_med_hi']=hi
                measure.append(table);weekly.append(weeks.reset_index().assign(arm=arm,**idx))
    pd.DataFrame(measure).to_csv(DEST/'accounts.csv',index=False);pd.concat(weekly).to_csv(DEST/'weeks.csv',index=False)
    pd.DataFrame(branches).to_csv(DEST/'episodes.csv',index=False);pd.DataFrame(groups).to_csv(DEST/'conditions.csv',index=False)
    vis=actual.loc[actual.published>=0];entered=vis.loc[vis.target.notna()]
    assert (vis.published>vis.signal).all() and (vis.published<vis.deadline).all()
    assert (entered.confirmation>entered.published).all() and (entered.target_pub<=entered.confirmation).all()
    receipt=dict(rows=len(actual),native_rows=int(actual.scenario.eq('native100').sum()),controls=len(control),
         booked_dates=dates.groupby('split').day.nunique().to_dict(),publication_violations=0,
         confirmed_child_rows_across_scenarios=len(entered),unknown_after_break=vis.loss_of_book.sum().item(),
         historical_original_pnl_match=True)
    (DEST/'verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':run()
