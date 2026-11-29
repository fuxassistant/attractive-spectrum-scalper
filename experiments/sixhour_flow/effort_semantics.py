"""Conditional interpretation of low versus high contracts spent per closed physical dollar brick."""
import numpy as np
import pandas as pd
from .effort_data import EFFORT
from .effort_eval import assemble
from .models import TRAIN_END
from .attribution import interval


def run():
    f=assemble();h=f[f.date<TRAIN_END];f['week']=pd.to_datetime(f.date).dt.to_period('W').astype(str)
    # Fixed strata retain comparable phase, local range, spread and recent completed-brick activity.
    strata=['phase']
    for source,name,quantiles in [('unit','vol_bin',[.33,.67]),('e60_bricks','bricks_bin',[.33,.67]),('spread_now','spread_bin',[.5]),('w60_range','range_bin',[.5])]:
        cut=np.unique(np.quantile(h[source],quantiles));f[name]=np.searchsorted(cut,f[source]);strata.append(name)
    frozen=f[f.date<TRAIN_END].groupby(strata).e60_contracts_per_brick.agg(n='size',low=lambda s:s.quantile(.25),high=lambda s:s.quantile(.75))
    g=f[f.date>=TRAIN_END].join(frozen,on=strata);g=g[(g.n>=40)&(g.high>g.low)].copy()
    g['cost']=np.select([g.e60_contracts_per_brick<=g.low,g.e60_contracts_per_brick>=g.high],['low','high'],default='middle')
    cut=h.groupby('phase').w60_signed.apply(lambda x:x.abs().quantile(.75));pressure=np.sign(g.w60_signed)
    strong=g.w60_signed.abs()>=g.phase.map(cut);weak_progress=(pressure*g.w60_net)<.25*g.unit
    g['sign']=g.t30_first05.gt(0).astype(float).where(g.t30_first05.notna()&g.t30_first05.ne(0))
    g['pressure_first']=(g.t30_first05*pressure>0).astype(float).where(g.sign.notna()&pressure.ne(0))
    g['follow_pressure']=np.where(pressure>0,g.t30_with,g.t30_against);g['against_pressure']=np.where(pressure>0,g.t30_against,g.t30_with)
    zones={'all':np.ones(len(g),bool),'strong_side_little_progress':strong&weak_progress,
           'strong_side_little_progress_near_dwell':strong&weak_progress&(g.dwell_dist<=g.unit)}
    rows=[];paired=[]
    for name,mask in zones.items():
        for split,z in g[mask].groupby('split'):
            for band,p in z.groupby('cost'):
                rows.append(dict(scope=name,split=split,cost=band,n=len(p),dates=p.date.nunique(),weeks=p.week.nunique(),
                   median_contracts=p.e60_volume.median(),median_bricks=p.e60_bricks.median(),median_cost=p.e60_contracts_per_brick.median(),
                   median_spread=p.spread_now.median(),median_swing=p.t30_swing.median(),mean_swing=p.t30_swing.mean(),
                   risk_q80=p.with_30s_mae.quantile(.80),first_with_brick=p.sign.mean(),first_with_pressure=p.pressure_first.mean(),
                   with_brick=p.t30_with.mean(),with_pressure=p.follow_pressure.mean(),against_pressure=p.against_pressure.mean()))
            for target in ['t30_swing','with_30s_mae','sign','pressure_first','t30_with','follow_pressure','against_pressure']:
                a=z[z.cost.ne('middle')].groupby(['week',*strata,'cost'])[target].agg(['mean','count']).unstack('cost')
                if a.empty or not {'low','high'}.issubset(a['mean'].columns):continue
                a=a.dropna();w=a['count'].min(axis=1);keep=w>0;w=w[keep];v=(a['mean']['high']-a['mean']['low'])[keep]
                if not len(w):continue
                weekly=(v*w).groupby(level='week').sum()/w.groupby(level='week').sum();lo,hi,mn,mx=interval(weekly)
                paired.append(dict(scope=name,split=split,target=target,matched_pairs=w.sum(),weeks=len(weekly),high_minus_low=np.average(v,weights=w),
                      weekly=weekly.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
    pd.DataFrame(rows).to_csv(EFFORT/'regimes.csv',index=False);pd.DataFrame(paired).to_csv(EFFORT/'regime_pairs.csv',index=False)
    frozen.reset_index().to_csv(EFFORT/'frozen_cost_thresholds.csv',index=False)


if __name__=='__main__':run()
