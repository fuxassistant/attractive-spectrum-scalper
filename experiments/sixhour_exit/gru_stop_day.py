"""Update the stop decision from shadow hypotheses that already matured earlier in the session."""
import json
import numpy as np
import pandas as pd
from .gru_stop_state import ROOT,BASE
from .gru_management_scores import sum_complete,weekly
from .gru_management_detail import drawdown
from .diagnostics import conf


def make(states,baseline,calendar):
    g=states.merge(baseline[['entry','ev']],on='entry',validate='one_to_one').sort_values('now').reset_index(drop=True)
    g['y']=(g.close-g.hold)/g.scale;g['residual']=g.y-g.ev;rows=[];prior=dict(zip(calendar[1:],calendar[:-1]))
    for r in g.itertuples():
        observed=g[(g.mature>=0)&(g.mature<r.now)&g.y.notna()];day=observed[observed.day.eq(r.day)];phase=day[day.phase.eq(r.phase)]
        previous=prior.get(r.day);yesterday=observed[observed.day.eq(previous)] if previous and (pd.Timestamp(r.day)-pd.Timestamp(previous)).days<=4 else observed.iloc[:0]
        row=dict(entry=r.entry,day=r.day,now=r.now,phase=r.phase,base=r.ev,base_close=r.ev>1e-8)
        for k,s in [('today',day),('yesterday',yesterday),('phase',phase)]:
            assert s.empty or s.mature.max()<r.now;n=len(s);row[k+'_n']=n;row[k+'_latest']=int(s.mature.max()) if n else -1
            row[k+'_mean']=s.y.mean();row[k+'_only']=n>=2 and s.y.mean()>1e-8
            gain=s.residual.sum()/(n+4);row[k+'_adjusted']=r.ev+gain>1e-8;row[k+'_residual_adjustment']=gain
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    state=pd.read_parquet(ROOT/'states.parquet');p=pd.read_parquet(ROOT/'forecasts.parquet');baseline=p[p.cadence.eq('daily')&p.view.eq('full')]
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');calendar=sorted(cal.index);q=make(state,baseline,calendar).set_index('entry');q.to_parquet(ROOT/'day_context.parquet')
    f=pd.read_parquet(BASE/'paths.parquet').set_index('entry');s=state.set_index('entry');candidate=['base_close','today_only','yesterday_only','phase_only','today_adjusted','phase_adjusted']
    c=pd.DataFrame({'day':f.day,'parent':f.parent,'always_close':f.vol});g=f.vol.copy();g.loc[s.index]=s.hold;c['hold']=g
    for a in candidate:
        tmp=f.vol.copy();tmp.loc[s.index]=s.close.where(q[a],s.hold);c[a]=tmp
    d=c.groupby('day').agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(f.day)]=0.;d=d.where(cal.parent_known,np.nan);out=[];count=[]
    for period,low,high in [('all','0000','9999'),('early','0000','2026-03-31'),('apr_may','2026-04-01','2026-05-31'),('jun_sep1','2026-06-01','2026-09-01'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        ds=d[(d.index>=low)&(d.index<=high)];known=ds.dropna();w=weekly(ds);common=w.dropna();branch=q[q.day.isin(ds.index)];signal=s.loc[branch.index]
        for a in ds:
            cash=known[a];difference=(w[a]-w.hold).dropna();lo,hi=conf(difference)
            out.append(dict(period=period,arm=a,common_days=len(cash),common_weeks=len(common),cash=cash.sum(),median_week=common[a].median(),
                  positive_days=cash.gt(1e-8).sum(),dd=drawdown(cash.to_numpy()),delta_vs_hold=(cash-known.hold).sum(),
                  delta_vs_full_daily=(cash-known.base_close).sum(),paired_median_hold=difference.median(),paired_lo=lo,paired_hi=hi,
                  closed=branch[a].sum() if a in candidate else np.nan,changed_base=(branch[a]!=branch.base_close).sum() if a in candidate else np.nan))
        for context in ('today','yesterday','phase'):
            for sign in (-1,1):
                hit=branch.index[branch[context+'_n'].ge(2)&(sign*branch[context+'_mean']).gt(1e-8)];z=signal.loc[hit];edge=z.close-z.hold
                count.append(dict(period=period,context=context,previous_sign=sign,n=len(hit),known=edge.count(),next_early_better=edge.gt(1e-8)[edge.notna()].mean(),next_close_adv=edge.mean(),next_sum=edge.sum()))
    pd.DataFrame(out).to_csv(ROOT/'day_accounts.csv',index=False);pd.DataFrame(count).to_csv(ROOT/'day_patterns.csv',index=False)
    (ROOT/'day_verification.json').write_text(json.dumps(dict(states=len(q),latest_maturity_before_decision=True,at_least_two_same_day=int(q.today_n.ge(2).sum()),at_least_two_same_phase=int(q.phase_n.ge(2).sum())),indent=2))


if __name__=='__main__':run()
