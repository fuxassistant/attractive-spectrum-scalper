"""Grant a stop-action cohort only after actual earlier out-of-sample advice earned cash."""
import json
import numpy as np
import pandas as pd
from .gru_stop_runtime import ROOT,CANON,BASE
from .gru_management_scores import weekly,sum_complete
from .gru_management_detail import drawdown
from .diagnostics import conf

DEST=ROOT/'support'


def run():
    DEST.mkdir(exist_ok=True);state=pd.read_parquet(CANON/'states.parquet');cal=pd.read_csv(BASE/'calendar.csv').set_index('day');dates=pd.to_datetime(cal.index,utc=True).asi8
    p=pd.concat([pd.read_parquet(CANON/'forecasts.parquet'),pd.read_parquet(ROOT/'mosaic/forecasts.parquet')],ignore_index=True)
    p=p[p.view.isin(['full','real_sequence','shift_sequence'])&p.cadence.ne('frozen')];info=[];actions={}
    for (view,cadence),z in p.groupby(['view','cadence']):
        f=z.merge(state[['entry','hold','close','scale','phase']],on='entry',validate='one_to_one').sort_values('now').reset_index(drop=True)
        f['edge']=f.close-f.hold;day=pd.to_datetime(f.day,utc=True).astype('int64');group=day if cadence=='daily' else day-pd.to_datetime(f.day,utc=True).dt.weekday*86400*10**9
        for rule in ['positive','strong','reverse']:
            label=view+'_'+cadence+'_'+rule;act=pd.Series(False,index=f.entry)
            for cutoff in np.sort(group.unique()):
                prev=dates[dates<cutoff];history=f[(day<cutoff)&f.mature.lt(cutoff)&f.edge.notna()&f.n_train.ge(80)]
                if len(prev)>90:history=history[pd.to_datetime(history.day,utc=True).astype('int64').ge(prev[-90])]
                if history.empty:continue
                thr=history.loc[history.ev.gt(1e-8),'ev'].median() if rule=='strong' else 0.
                if not np.isfinite(thr):continue
                x=history[history.ev.lt(-1e-8)] if rule=='reverse' else history[history.ev.gt(thr+1e-8)]
                dd=x.groupby('day').edge.mean();n=len(x);days=len(dd);mean=dd.mean();se=dd.std()/np.sqrt(days) if days>1 else np.nan
                passed=bool(n>=30 and days>=12 and mean>se);live=f[(group==cutoff)&f.n_train.ge(80)]
                take=live[live.ev.lt(-1e-8)] if rule=='reverse' else live[live.ev.gt(thr+1e-8)]
                if passed:act.loc[take.entry]=True
                latest=int(x.mature.max()) if n else -1;assert latest<cutoff
                info.append(dict(arm=label,cutoff=cutoff,latest=latest,threshold=thr,history=n,days=days,mean=mean,heuristic_se=se,passed=passed,eligible=len(take),activated=len(take) if passed else 0))
            actions[label]=act
        actions[view+'_'+cadence+'_ungated']=pd.Series(f.ev.gt(1e-8).to_numpy(),index=f.entry)
    act=pd.DataFrame(actions).reindex(state.entry).fillna(False).astype(bool);act.index.name='entry';act.to_parquet(DEST/'actions.parquet');pd.DataFrame(info).to_parquet(DEST/'access.parquet',index=False)
    src=pd.read_parquet(BASE/'paths.parquet').set_index('entry');s=state.set_index('entry');cash=pd.DataFrame({'parent':src.parent,'close':src.vol,'day':src.day});hold=src.vol.copy();hold.loc[s.index]=s.hold;cash['hold']=hold
    for arm in act:
        c=src.vol.copy();c.loc[s.index]=s.close.where(act[arm],s.hold);cash[arm]=c
    d=cash.groupby('day').agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(src.day)]=0.;d=d.where(cal.parent_known,np.nan);stats=[]
    for period,low,up in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        b=d[(d.index>=low)&(d.index<=up)];common=b.dropna();w=weekly(b);wk=w.dropna();states=s[s.day.isin(b.index)]
        for arm in b:
            close_ids=act.index[act[arm]&act.index.isin(states.index)] if arm in act else [];closed=states.loc[close_ids];measured=closed.close-closed.hold
            delta=(w[arm]-w.hold).dropna();lo,hi=conf(delta)
            stats.append(dict(period=period,arm=arm,calendar=len(b),days=len(common),weeks=len(wk),cash=common[arm].sum(),median_week=wk[arm].median(),
                paired_sum=(common[arm]-common.hold).sum(),paired_med=delta.median(),ci_lo=lo,ci_hi=hi,positive_days=common[arm].gt(1e-8).sum(),drawdown=drawdown(common[arm].to_numpy()),
                close_count=len(closed),close_dates=closed.day.nunique(),all_trade_edge=measured.sum(),all_trade_known=measured.count(),profiled_commands=len(states)))
    pd.DataFrame(stats).to_csv(DEST/'accounts.csv',index=False)
    (DEST/'verification.json').write_text(json.dumps(dict(calibrations=len(info),actions=len(act),all_sources_strictly_mature_before_cutoff=True),indent=2))


if __name__=='__main__':run()
