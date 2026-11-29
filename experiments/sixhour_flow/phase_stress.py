"""Audit the best observed frozen phase map without selecting a new configuration."""
from itertools import product
import numpy as np
import pandas as pd
from .organizer import DEST
from .models import partition
from .quarter_build import QUARTER,DATA
from .quarter_eval import first_slots,days,metrics,random_controls

PHASE=('London','Overlap','NY')
CUTS=('2026-03-02','2026-03-09','2026-03-16','2026-03-23','2026-04-01')


def panel():
    parts=[pd.read_parquet(p) for p in sorted(DATA.glob('*.parquet'))];f=pd.concat([x for x in parts if len(x)],ignore_index=True)
    panes={}
    for (source,kind),p in f.groupby(['source','kind']):
        p=p.sort_values(['date','decision_ns','uid']).reset_index(drop=True)
        for coverage,lats in [('paired',(100,)),('all_latency',(0,100,350))]:
            labels=[f'phase_end_{bank}_{choice}_{lat}' for bank,choice,lat in product(('real','mirror'),('pass','reflect'),lats)]
            panes[source,kind,coverage]=first_slots(p,p[labels].notna().all(axis=1).to_numpy())
    return panes


def plans(panes,persist=True):
    rows=[];rules={}
    for origin in ('sampled','native'):
        p=panes[origin,'edge','paired'];a='phase_end_real_pass_100';b='phase_end_real_reflect_100'
        for cutoff in CUTS:
            m={}
            for phase in PHASE:
                z=p[(p.phase==phase)&(p.date<cutoff)].dropna(subset=[a,b]).tail(20);pa=z[a].mean();re=z[b].mean()
                action=0 if len(z)<8 or max(pa,re)<=0 else (1 if pa>=re else -1);m[phase]=action
                rows.append(dict(origin=origin,cutoff=cutoff,phase=phase,n=len(z),first_date=z.date.min(),last_date=z.date.max(),mean_pass=pa,mean_reflect=re,action=action))
            rules[origin,cutoff]=m
    if persist:pd.DataFrame(rows).to_csv(QUARTER/'frozen_phase_map.csv',index=False)
    return rules


def calc(g,choice,lat,calendar,tag,fixed_risk=False):
    a=g[f'phase_end_real_pass_{lat}'].to_numpy().copy();b=g[f'phase_end_real_reflect_{lat}'].to_numpy().copy()
    if fixed_risk:
        a*=np.minimum(1.,1./(g.width+g.offset+g.spread/2));b*=np.minimum(1.,1./(g.width-g.offset+g.spread/2))
    return metrics(days(g,choice,a,b,calendar),dict(**tag,latency=lat,sizing='one_risk' if fixed_risk else 'one_oz'))


def run():
    calendar=np.array([p.stem for p in sorted(DEST.glob('*.parquet'))]);panes=panel();rules=plans(panes);rows=[];wks=[];nulls=[];null_runs=[];full=[]
    for (source,kind,coverage),allg in panes.items():
        g=allg[allg.date>='2026-04-01'].copy().reset_index(drop=True);dates=calendar[calendar>='2026-04-01']
        for (origin,cut),rule in rules.items():
            if cut!=CUTS[-1] and (source!=origin or kind!='edge' or coverage!='paired'):continue
            choice=g.phase.map(rule).to_numpy();mask=choice!=0;tag=dict(source=source,kind=kind,origin=origin,cutoff=cut,coverage=coverage)
            options={'frozen':choice}
            if cut==CUTS[-1] and coverage=='paired':
                options.update(opposite=-choice,always_pass=mask.astype(int),always_reflect=-mask.astype(int),always_long=g.toward.to_numpy()*mask,always_short=-g.toward.to_numpy()*mask)
            for mode,v in options.items():
                for latency in ((0,100,350) if coverage=='all_latency' else (100,)):
                    rr,ww=calc(g,v,latency,dates,dict(**tag,mode=mode));rows.extend(rr);wks.extend(ww)
                    if mode=='frozen' and cut==CUTS[-1] and coverage=='paired':
                        rr,ww=calc(g,v,latency,dates,dict(**tag,mode=mode),True);rows.extend(rr);wks.extend(ww)
            if cut==CUTS[-1] and coverage=='paired' and kind=='edge' and mask.any():
                z=g[mask].copy().reset_index(drop=True);mapped=choice[mask];a=z.phase_end_real_pass_100.to_numpy();b=z.phase_end_real_reflect_100.to_numpy()
                pa=np.where(mapped>0,a,b);re=np.where(mapped>0,b,a);z['toward']=z.toward*mapped
                rr,rs=random_controls(z,pa,re,dates,tag);nulls.extend(rr);null_runs.extend(rs)
        if kind=='edge' and coverage=='paired':
            for vector in product((-1,0,1),repeat=3):
                rule=dict(zip(PHASE,vector));choice=g.phase.map(rule).to_numpy();tag=dict(source=source,kind=kind,London=vector[0],Overlap=vector[1],NY=vector[2])
                rr,_=calc(g,choice,100,dates,tag);full.extend(rr)
    pd.DataFrame(rows).to_csv(QUARTER/'frozen_stress.csv',index=False);pd.concat(wks).to_csv(QUARTER/'frozen_weeks.csv',index=False)
    pd.DataFrame(nulls).to_csv(QUARTER/'frozen_sign_controls.csv',index=False);pd.DataFrame(null_runs).to_parquet(QUARTER/'frozen_sign_draws.parquet',index=False)
    pd.DataFrame(full).to_csv(QUARTER/'all_phase_assignments.csv',index=False)


if __name__=='__main__':run()
