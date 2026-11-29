"""Matched forward paths, actual trade costs and distinct-date support for mature walls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json


AXES=['old_cycles','preanchor_roundtrips','direct_roundtrips','alive_roundtrips','middle_roundtrips']
METRICS=['net','gross','mae_close','win','tail','soft_escape','strong_escape','strong_center','width','atr10']


def disjoint(d):
    cutoff=-1;count=0
    for start,end in zip((d.minute-d.lookback).to_numpy(),(d.event_minute+9).to_numpy()):
        if start>=cutoff:count+=1;cutoff=end
    return count


def summary(d,cohort,axis,granularity):
    v=d.copy();v['bucket']=np.minimum(2,v[axis]).astype(int);groups=['bucket']
    if granularity=='year':groups+=['year']
    if granularity=='scale':groups+=['lookback','tilted']
    rows=[]
    for _,g in v.groupby(groups,observed=True):
        g=g.sort_values('event_minute');z=g[g.status.eq(1)];q=g[g.strong_class<3];soft=g[g.soft_class<3]
        h=g.minute.value_counts();days=g.day.value_counts();rows.append(dict(cohort=cohort,axis=axis,granularity=granularity,
           bucket=int(g.bucket.iloc[0]),year=int(g.year.iloc[0]) if granularity=='year' else 0,
           lookback=int(g.lookback.iloc[0]) if granularity=='scale' else 0,tilted=int(g.tilted.iloc[0]) if granularity=='scale' else -1,
           signals=len(g),slots=len(h),dates=len(days),weeks=g.week.nunique(),years=g.year.nunique(),
           disjoint_intervals=disjoint(g),highest_day=int(days.max()),top_5_dates=int(days.nlargest(5).sum()),
           known=len(z),net_sum=z.net.sum(),net_mean=z.net.mean(),gross_mean=z.gross.mean(),loss_tail=z['tail'].mean(),
           strong_known=len(q),strong_escape=(q.strong_class==1).mean(),strong_center=(q.strong_class==0).mean(),
           strong_amb=(g.strong_class==3).sum(),strong_gap=(g.strong_class==4).sum(),soft_known=len(soft),soft_escape=(soft.soft_class==1).mean(),
           long=int((g.side==1).sum()),median_width=g.width.median(),median_atr=g.atr10.median(),mean_near_visits=g.near_visits.mean()))
    return rows


def matched(d,cohort,axis,hours,case_bucket,spec):
    a=d[(d.status==1)&(d.strong_class<3)&(d.soft_class<3)].copy();a['bucket']=np.minimum(2,a[axis]).astype(int)
    a['time_bin']=(a.event_minute%1440)//(hours*60)
    a['width_bin']=np.digitize(a.width,[.4,.6,.8,1.25,2,3.5]);a['risk_bin']=np.digitize(a.risk,[.23,.35,.55,1.])
    a['era']=np.where(a.year<=2019,0,1);a['atr_band']=np.digitize(a.atr10,[.30,.6,1.0,1.8])
    keys=['year','phase','side','lookback','tilted','tactic','time_bin','width_bin','risk_bin'] if spec=='strict' else ['era','side','tactic','time_bin','width_bin','risk_bin','atr_band']
    a['stratum']=pd.factorize(pd.MultiIndex.from_frame(a[keys]))[0];case=a[a.bucket.eq(case_bucket)].copy();c=a[a.bucket.eq(0)].copy()
    had=len(case);tot=c.groupby('stratum').agg(nt=('day','size'),dt=('day','nunique'))
    by=c.groupby(['stratum','week']).agg(nw=('day','size'),dw=('day','nunique'))
    case=case.join(tot,on='stratum').join(by,on=['stratum','week']);case['otherN']=case.nt-case.nw.fillna(0)
    case=case[(case.otherN>=5)&(case.dt-case.dw.fillna(0)>=3)].copy();case['unit']=1/case.otherN
    if case.empty:return []
    weight=case.groupby('stratum').unit.sum().rename('tw');weekweight=case.groupby(['stratum','week']).unit.sum().rename('ww')
    c=c.join(weight,on='stratum').join(weekweight,on=['stratum','week']);c['weight']=c.tw-c.ww.fillna(0);c=c[c.weight>1e-12]
    n=len(case);w=c.weight.to_numpy();cv=case[METRICS].to_numpy(float);ref=c[METRICS].to_numpy(float)
    if not np.isclose(n,w.sum(),rtol=1e-8):raise ValueError('Unbalanced matched controls')
    cf=pd.DataFrame(cv,columns=METRICS);cf['n']=1;cf['week']=case.week.to_numpy();co=pd.DataFrame(w[:,None]*ref,columns=METRICS);co['n']=w;co['week']=c.week.to_numpy()
    sums=cf.groupby('week').sum().join(co.groupby('week').sum(),how='outer',lsuffix='_case',rsuffix='_ref').fillna(0).to_numpy();rng=np.random.default_rng(974200)
    draw=rng.multinomial(len(sums),np.full(len(sums),1/len(sums)),1000)@sums
    end=len(METRICS);stable=(draw[:,end]>0)&(draw[:,-1]>0)
    res=draw[stable,:end]/draw[stable,end,None]-draw[stable,end+1:-1]/draw[stable,-1,None];lo,hi=np.quantile(res,[.025,.975],axis=0)
    v=cv.mean(axis=0);r=np.average(ref,weights=w,axis=0);days=case.day.nunique();weeks=case.week.nunique()
    return [dict(cohort=cohort,axis=axis,match_spec=spec,time_bin_hours=hours,case_bucket=case_bucket,metric=key,eligible_cases=had,matched_cases=n,
                matched_days=days,matched_weeks=weeks,control_rows=len(c),control_days=c.day.nunique(),effective_controls=w.sum()**2/(w@w),
                case=v[i],control=r[i],diff=v[i]-r[i],lo=lo[i] if weeks>=10 else np.nan,hi=hi[i] if weeks>=10 else np.nan) for i,key in enumerate(METRICS)]


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);a=p.parse_args();src=a.source;parts=[]
    for yr in range(2018,2023):
        f=src/str(yr);x=pd.read_parquet(f/'states.parquet');y=pd.read_parquet(f/'outcomes.parquet').drop(columns=['W']);parts.append(x.merge(y,on=['minute','action'],validate='1:1'))
    d=pd.concat(parts,ignore_index=True).sort_values(['minute','action']);d['win']=d.net>0;d['soft_escape']=d.soft_class.eq(1);d['strong_escape']=d.strong_class.eq(1);d['strong_center']=d.strong_class.eq(0)
    fixed=d[d.fixed].copy();fixed['geometry_priority']=np.argsort([2,3,0,1,4,5])[fixed.action//18];fixed['role']=fixed.action%3
    one=fixed.sort_values(['minute','geometry_priority','role']).drop_duplicates('minute')
    populations={'original_all':d[d.benchmark],'original_near':d[d.benchmark&d.near.eq(1)],
                 'original_fixed_3m_touch':d[d.benchmark&d.near.eq(1)&d.tactic.eq(0)],
                 'fixed_9m_near':one[one.near.eq(1)],'fixed_9m_all_geometries_near':fixed[fixed.near.eq(1)]}
    rare=populations['original_near'].query('alive_roundtrips>=2').copy();rare['signal_utc']=pd.to_datetime(rare.event_minute,unit='m',utc=True)
    rare[['signal_utc','phase','action','side','lookback','tilted','lower','upper','W','risk','near_visits','alive_roundtrips','middle_roundtrips','strong_class','net']].to_csv(src/'mature_dates.csv',index=False)
    ro=[];effects=[];touch=[]
    for label,g in populations.items():
        for axis in AXES:
            ro+=summary(g,label,axis,'all')
            if axis in ('direct_roundtrips','alive_roundtrips'):ro+=summary(g,label,axis,'year');ro+=summary(g,label,axis,'scale')
        if label=='original_near':
            for axis in ('near_visits','alive_near_visits','resolved_return'):
                if axis in g:ro+=summary(g,label,axis,'all')
            for count,z in g.groupby(np.minimum(g.near_visits,2)):
                touch.append(dict(near_visits=int(count),signals=len(z),direct_1plus=int((z.direct_roundtrips>=1).sum()),
                  direct_2plus=int((z.direct_roundtrips>=2).sum()),alive_2plus=int((z.alive_roundtrips>=2).sum()),center_hops_known=True))
        if label in ('original_near','original_fixed_3m_touch','fixed_9m_near','fixed_9m_all_geometries_near'):
            for axis in ('direct_roundtrips','alive_roundtrips'):
                for spec,hours in (('strict',1),('strict',3),('broader_with_atr',1)):
                    for b in (1,2):effects+=matched(g,label,axis,hours,b,spec)
    pd.DataFrame(ro).to_csv(src/'support.csv',index=False);pd.DataFrame(effects).to_csv(src/'matched.csv',index=False);pd.DataFrame(touch).to_csv(src/'touches_vs_rotations.csv',index=False)
    write_json(src/'analysis.json',dict(status='PRE2023_ROUNDTRIP_SUPPORT_COMPLETE',axes=AXES,cohorts=list(populations),code=sha256(Path(__file__)),
       inputs=sha256(src/'complete.json'),match='Same calendar year/phase/side/scale/tilt/tactic/UTC hour/width and derived risk bands. 3-hour diagnostic. Controls with zero circuits from other weeks only, >=5 cases on >=3 distinct dates. All duplicates of same geometry stay segregated by quota. Predefined one fixed 9min arm uses first available original geometry priority.',
       broader='Same era (2018-19/2020-22), side, tactic, UTC hour, width, dollar risk and ATR bands. Allows different geometries and phase. A control comes from a different week than the matched case.',
       uncertainty='Joint UTC-week bootstrap preserving reused control weights, resample case and control weighted means separately; 95% intervals only if at least 10 exposed weeks. Independent accounts still share the market; distinct dates and disjoint complete lookback+9m path windows reported separately.'))


if __name__=='__main__':main()
