"""Two decisions at separate timestamps, with delayed feedback on the old and child books."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .migration import DEST,BASE,OUT
from .learn import fit,design
from .migration_scores import json,book,summarize


def estimates(f):
    f=f.copy();f['elapsed']=(f.published-f.signal)/1e9;f['remaining']=(f.deadline-f.published)/60e9
    f['adverse_center']=f.side*(f.old_px-f.new_center);f['confirm_secs']=(f.confirmation-f.published)/1e9
    f['way']=f.direction*f.side
    at_birth=['side','prob','elapsed','remaining','separation','adverse_center','modal_seconds','near_seconds']
    at_break=at_birth+['way','confirm_secs','clear','risk_room','new_spread']
    x0=design(f,at_birth);x1=design(f,at_break)
    dt=pd.to_datetime(f.day,utc=True);day=pd.Series([r.value for r in dt],index=f.index);week=day-dt.dt.weekday*86400*10**9
    split=f.split.ne('train');frozen=pd.Timestamp('2026-04-01',tz='UTC').value
    published=f.published.ge(0);candidate=published&f.target.notna();days=np.sort(day.unique());out=[]
    for cadence in ('frozen','daily','weekly'):
        group=pd.Series(frozen,index=f.index) if cadence=='frozen' else (day if cadence=='daily' else week)
        for cut in sorted(group[split].unique()):
            past=day.lt(cut);prior=days[days<cut]
            if cadence!='frozen' and len(prior)>60:past=past&day.ge(prior[-60])
            apply=split&group.eq(cut);rec=f.loc[apply,['id','day','split','scenario','published','confirmation']].copy();rec['cutoff']=cut;rec['cadence']=cadence
            for gate,stamp,y,end,mask,x in [('close',f.published,f.close-f.old,np.maximum(f.close_end,f.old_end),published,x0),
                                       ('either',f.confirmation,f.either-f.close,np.maximum(f.either_end,f.close_end),candidate,x1),
                                       ('runner',f.confirmation,f.runner-f.close,np.maximum(f.runner_end,f.close_end),candidate,x1)]:
                train=past & mask & end.lt(cut) & end.ge(0)&y.notna();score=mask&apply
                rec[gate+'_pred']=np.nan;rec[gate+'_n']=int(train.sum());rec[gate+'_last']=int(end[train].max()) if train.any() else -1
                if score.any():
                    assert cut<=stamp[score].min();rec.loc[f.index[score],gate+'_pred']=fit(train,x,y,score)
            out.append(rec)
    return pd.concat(out,ignore_index=True)


def run():
    f=pd.read_parquet(DEST/'paths.parquet').query("scenario=='native100'").reset_index(drop=True)
    pred=estimates(f);pred.to_parquet(DEST/'predictions.parquet',index=False)
    cal=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')[['day','split']]
    sept=pd.DataFrame(json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text()))
    cal=pd.concat([cal,sept[['date']].rename(columns={'date':'day'}).assign(split='sept')],ignore_index=True)
    base=f[f.split=='train'].prob;scores=[]
    for q in (.25,.75):
        g=f[f.prob>=base.quantile(q)]
        for (cadence,split),p in pred.groupby(['cadence','split']):
            z=g[g.split==split].merge(p.drop(columns=['day','split','scenario','published','confirmation']),on='id',validate='one_to_one')
            cancel=z.close_pred.gt(0)&z.published.ge(0)
            choose_runner=z.runner_pred.gt(z.either_pred)&z.runner_pred.gt(0)
            choose_fixed=z.either_pred.gt(0)&~choose_runner
            for policy,allowed,renew in [('old_only',np.zeros(len(z),bool),False),('cancel',cancel,False),
                    ('always_cancel_then_select',z.published.ge(0),True),('two_stage',cancel,True)]:
                arm=np.where(allowed,'close','old')
                if renew:
                    arm=np.where(allowed,'monitor',arm)
                    arm=np.where(allowed&choose_fixed,'either',np.where(allowed&choose_runner,'runner',arm))
                tab=z.copy();tab['pnl']=tab.old;tab['end']=tab.old_end;tab['action']=arm
                for a in np.unique(arm):
                    ix=arm==a;tab.loc[ix,'pnl']=tab.loc[ix,a];tab.loc[ix,'end']=tab.loc[ix,a+'_end']
                stat,led,weeks=summarize(tab,cal.loc[cal.split==split,'day'])
                scores.append(dict(quantile=q,cadence=cadence,split=split,policy=policy,**stat,
                        revoked=int((led.action.ne('old')&led.published.ge(0)).sum()),children=int(led.action.isin(['either','runner']).sum())))
    pd.DataFrame(scores).to_csv(DEST/'adaptive_accounts.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
