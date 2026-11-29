"""Same stop commands and common-calendar payout for refreshed market representations."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .gru_stop_runtime import ROOT,CANON,BASE
from .gru_stop_errors import ci_mean
from .gru_management_scores import weekly,sum_complete


def run():
    groups=[pd.read_parquet(CANON/'forecasts.parquet'),pd.read_parquet(ROOT/'forecasts.parquet')];s=pd.read_parquet(CANON/'states.parquet').merge(pd.read_parquet(ROOT/'features.parquet'),on='entry',validate='one_to_one')
    if (ROOT/'mosaic/forecasts.parquet').exists():
        groups.append(pd.read_parquet(ROOT/'mosaic/forecasts.parquet'));s=s.merge(pd.read_parquet(ROOT/'mosaic/features.parquet'),on='entry',validate='one_to_one')
    p=pd.concat(groups,ignore_index=True);s=s.set_index('entry')
    src=pd.read_parquet(BASE/'paths.parquet').set_index('entry');cal=pd.read_csv(BASE/'calendar.csv').set_index('day');cash=pd.DataFrame({'parent':src.parent,'close':src.vol,'day':src.day})
    tmp=src.vol.copy();tmp.loc[s.index]=s.hold;cash['hold']=tmp;events={};metrics=[];semantic=[]
    for (view,cadence),zz in p.groupby(['view','cadence']):
        q=zz.set_index('entry').reindex(s.index);baseline=p[p.view.eq('full')&p.cadence.eq(cadence)].set_index('entry').reindex(s.index)
        for target,c in [('ev',0.),('p_close',.5),('p_risk',.5)]:
            mask=q[target].gt(c+1e-8);arm=view+'_'+cadence+'_'+target;tmp=src.vol.copy();tmp.loc[s.index]=s.close.where(mask,s.hold);cash[arm]=tmp;events[arm]=mask
        for period,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
            eligible=s.day.between(lo,hi)&s.hold.notna()&s.close.notna()&q.n_train.ge(80);z=s[eligible];adv=z.close-z.hold
            for target,label in [('p_close',adv.gt(1e-8)),('p_risk',z.future_first_g.eq(-1))]:
                ids=z.index if target=='p_close' else z.index[z.future_first_g.ne(-2)];y=label.loc[ids].astype(float);v=q.loc[ids,target];control=baseline.loc[ids,target];w=pd.to_datetime(z.loc[ids,'day']).dt.to_period('W-SUN').astype(str)
                if not len(y):continue
                diff=(v-y)**2-(control-y)**2;l,h=ci_mean(diff,w)
                metrics.append(dict(period=period,view=view,cadence=cadence,target=target,n=len(y),auc=roc_auc_score(y,v) if y.nunique()>1 else np.nan,
                   prevalence=y.mean(),brier=np.mean((v-y)**2),fixed_view_brier=np.mean((control-y)**2),difference=diff.mean(),ci_lo=l,ci_hi=h,
                   value_rank=q.loc[ids,'ev'].corr(adv.loc[ids],method='spearman')))
    d=cash.groupby('day').agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(src.day)]=0.;d=d.where(cal.parent_known,np.nan);rows=[]
    for period,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        ds=d[(d.index>=lo)&(d.index<=hi)];w=weekly(ds);common=w.dropna();days=ds.dropna();sub=s[s.day.isin(ds.index)&s.close.notna()&s.hold.notna()]
        for name in d:
            v=days[name];z=common[name];rows.append(dict(period=period,arm=name,days=len(v),weeks=len(z),cash=v.sum(),median_week=z.median(),positive_weeks=z.gt(1e-8).sum(),
                    positive_days=v.gt(1e-8).sum(),delta_hold=(v-days.hold).sum(),paired_median=(z-common.hold).median(),close_commands=int(events[name][s.day.isin(ds.index)].sum()) if name in events else np.nan))
        subsets={'other_phase':sub.changed_phase.eq(1),'same_phase':sub.changed_phase.eq(0),'new_front':sub.real_front_new.eq(1),'old_front':sub.real_front_new.eq(0),
                     'tight_both':sub.real_near_goal.le(1)&sub.real_near_rear.le(1),'room_ahead':sub.real_near_goal.gt(1)&sub.real_near_rear.le(1),
                     'near_ahead':sub.real_near_goal.le(1)&sub.real_near_rear.gt(1),'room_both':sub.real_near_goal.gt(1)&sub.real_near_rear.gt(1),
                     'up_SMA_VWAP':sub.sma20_slope.gt(0)&sub.vwap20_slope.gt(0),'down_SMA_VWAP':sub.sma20_slope.lt(0)&sub.vwap20_slope.lt(0)}
        if 'm_clock_amplitude_change' in sub:
            subsets.update(shrinking_legs=sub.m_clock_amplitude_change.lt(-.4),expanding_legs=sub.m_clock_amplitude_change.gt(.4),
                         shrinking_faster=sub.m_clock_amplitude_change.lt(-.4)&sub.m_clock_time_change.lt(-.4),
                         expanding_faster=sub.m_clock_amplitude_change.gt(.4)&sub.m_clock_time_change.lt(-.4),
                         last_leg_along=sub.m_clock_leg1.gt(0),last_leg_against=sub.m_clock_leg1.lt(0))
        for name,mask in subsets.items():
            z=sub[mask];adv=z.close-z.hold;risk=z[z.future_first_g.ne(-2)];semantic.append(dict(period=period,condition=name,n=len(z),known_risk=len(risk),
                  first_adverse=risk.future_first_g.eq(-1).mean(),close_better=adv.gt(1e-8).mean(),mean_close_adv=adv.mean(),median_close_adv=adv.median()))
    pd.DataFrame(rows).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(metrics).to_csv(ROOT/'prediction.csv',index=False);pd.DataFrame(semantic).to_csv(ROOT/'conditions.csv',index=False)


if __name__=='__main__':run()
