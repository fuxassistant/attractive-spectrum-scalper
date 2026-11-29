"""Exposure-matched side and place controls for quarter-of-previous-range barriers."""
from collections import deque
import numpy as np
import pandas as pd
from .organizer import DEST
from .quarter_build import QUARTER,DATA
from .models import TRAIN_END,partition


def first_slots(g,support):
    chosen=[];busy=-1;previous=None
    for i,r in enumerate(g.itertuples()):
        if r.date!=previous:busy=-1;previous=r.date
        if r.decision_ns<=busy:continue
        chosen.append(i);busy=r.release if support[i] else np.iinfo('int64').max
    sub=g.iloc[chosen].copy().reset_index(drop=True);sub['supported']=support[chosen];return sub


def state_actions(g,clock):
    daily=np.zeros(len(g),dtype='int8');weekly=daily.copy();frozen=daily.copy()
    phases=('London','Overlap','NY');mem={p:deque(maxlen=20) for p in phases};old_week=None;fixed=None
    previous_release=None
    for day,group in g.groupby('date',sort=True):
        if 'release' in group:
            if previous_release is not None:assert previous_release<group.decision_ns.min()
            previous_release=group.release.max()
        pred={}
        for p in phases:
            if len(mem[p])<8:pred[p]=0;continue
            a,b=np.mean(mem[p],axis=0);pred[p]=1 if a>0 and a>=b else (-1 if b>0 else 0)
        week=pd.Timestamp(day).to_period('W')
        if week!=old_week:week_pred=pred.copy();old_week=week
        if day>=TRAIN_END and fixed is None:fixed=pred.copy()
        for i in group.index:
            ph=g.phase.iat[i];daily[i]=pred[ph];weekly[i]=week_pred[ph];frozen[i]=fixed[ph] if fixed is not None else 0
        for i in group.index:
            a=g[f'{clock}_real_pass_100'].iat[i];b=g[f'{clock}_real_reflect_100'].iat[i]
            if np.isfinite(a) and np.isfinite(b):mem[g.phase.iat[i]].append((a,b))
    return {'daily20_phase':daily,'weekly20_phase':weekly,'frozen20_phase':frozen}


def days(g,choice,a,b,calendar):
    pay=np.select([choice>0,choice<0],[a,b],default=0.).astype(float)
    issued=choice!=0;unknown=issued&(~g.supported.to_numpy()|~np.isfinite(pay));pay[unknown]=np.nan
    table=pd.DataFrame(dict(date=g.date,pay=pay,sent=issued,unknown=unknown));q=table.groupby('date').agg(net=('pay','sum'),n=('sent','sum'),missing=('unknown','sum'))
    out=pd.DataFrame({'date':calendar}).join(q,on='date').fillna({'net':0.,'n':0,'missing':0});out.loc[out.missing>0,'net']=np.nan
    out['split']=out.date.map(partition);out['week']=pd.to_datetime(out.date).dt.to_period('W').dt.start_time.dt.date.astype(str)
    return out


def weeks(p):
    w=p.groupby('week').agg(n_days=('date','size'),attempts=('n','sum'),unknown=('missing','sum'),net=('net','sum'))
    w.loc[w.unknown>0,'net']=np.nan;return w


def metrics(d,tag):
    totals=[];tables=[]
    for split,q in d.groupby('split',sort=False):
        w=weeks(q);x=w.net.dropna();known=q.net.dropna();remain=[x.drop(i).median() for i in x.index] if len(x)>1 else [np.nan]
        totals.append(dict(**tag,split=split,dates=len(q),orders=int(q.n.sum()),median_orders=q.n.median(),active_dates=sum(q.n>0),
                      known_dates=len(known),net=known.sum(),median_day=known.median(),worst_date=known.min(),
                      known_weeks=len(x),positive_weeks=sum(x>1e-8),median_week=x.median(),worst_week=x.min(),
                      five_count=w.loc[w.n_days==5,'net'].count(),five_median=w.loc[w.n_days==5,'net'].median(),
                      loo_median_low=min(remain),loo_median_high=max(remain),without_best_date=known.sum()-known.max() if len(known) else np.nan,
                      without_best_week=x.sum()-x.max() if len(x) else np.nan))
        tables.append(w.reset_index().assign(**tag,split=split))
    return totals,tables


def random_controls(g,a,b,calendar,tag,draws=256):
    rng=np.random.default_rng(212904);n=len(g);side=g.toward.to_numpy();coin=rng.integers(2,size=(n,draws)).astype(bool)
    perm=np.zeros((n,draws),dtype=bool)
    for _,p in g.groupby(['split','phase']):
        take=p.index.to_numpy();vec=side[take]
        for j in range(draws):perm[take,j]=rng.permutation(vec)==vec
    date_i=np.searchsorted(calendar,g.date);known=g.supported.to_numpy()&np.isfinite(a)&np.isfinite(b)
    day_bad=np.bincount(date_i,weights=(~known).astype(int),minlength=len(calendar))>0
    d=pd.DataFrame({'date':calendar,'split':[partition(x) for x in calendar]});d['week']=pd.to_datetime(d.date).dt.to_period('W').astype(str)
    rows=[];byseed=[]
    for design,sel in [('independent',coin),('phase_sign_permutation',perm)]:
        # The first two columns are the actual approach and its exact opposing ticket.
        select=np.column_stack([np.ones(n,bool),np.zeros(n,bool),sel]);pay=np.where(select,a[:,None],b[:,None]);day=np.zeros((len(calendar),draws+2))
        np.add.at(day,date_i,np.nan_to_num(pay));day[day_bad,:]=np.nan
        for s,part in d.groupby('split'):
            w=[day[p.index].sum(axis=0) for _,p in part.groupby('week') if not day_bad[p.index].any()]
            if not w:continue
            cents=np.asarray(w);med=np.median(cents,axis=0);sums=np.nansum(day[part.index],axis=0);null=med[2:]
            rows.append(dict(**tag,split=s,design=design,draws=draws,n_weeks=len(w),orders=sum(g.split==s),
                          actual_med=med[0],opposite_med=med[1],null_q05=np.quantile(null,.05),null_median=np.median(null),null_q95=np.quantile(null,.95),
                          as_good_med=int(sum(null>=med[0]-1e-8)),actual_net=sums[0],as_good_net=int(sum(sums[2:]>=sums[0]-1e-8))))
            byseed.extend(dict(**tag,split=s,design=design,seed=j,median=med[j+2],net=sums[j+2]) for j in range(draws))
    return rows,byseed


def run():
    calendar=np.array([p.stem for p in sorted(DEST.glob('*.parquet'))]);paths=sorted(DATA.glob('*.parquet'));assert [p.stem for p in paths]==list(calendar)
    mats=[pd.read_parquet(p) for p in paths];f=pd.concat([m for m in mats if len(m)],ignore_index=True)
    sums=[];all_weeks=[];nulls=[];seeds=[];attrib=[]
    for (source,kind),panel in f.groupby(['source','kind']):
        panel=panel.sort_values(['date','decision_ns','uid']).reset_index(drop=True)
        for clock in ('renko','phase_end'):
            fields=[f'{clock}_{bank}_{arm}_{lag}' for bank in ('real','mirror') for arm in ('pass','reflect') for lag in (0,100,350)]
            pair=[k for k in fields if k.endswith('_100')]
            supports={'matched100':panel[pair].notna().all(axis=1),'all_latencies':panel[fields].notna().all(axis=1),
                      'own_pass_100':panel[f'{clock}_real_pass_100'].notna()}
            for coverage,mask in supports.items():
                g=first_slots(panel,mask.to_numpy());n=len(g);one=np.ones(n,dtype='int8');tag=dict(source=source,kind=kind,clock=clock,coverage=coverage)
                if coverage=='matched100':
                    pa=g[f'{clock}_real_pass_100'].to_numpy();re=g[f'{clock}_real_reflect_100'].to_numpy();rb,rs=random_controls(g,pa,re,calendar,tag)
                    nulls.extend(rb);seeds.extend(rs)
                    for (s,ph,dr),q in g.groupby(['split','phase','toward']):
                        known=q[q.supported];p=known[f'{clock}_real_pass_100'];attrib.append(dict(**tag,split=s,phase=ph,side=dr,attempts=len(q),known=len(known),sum_cash=p.sum(),median_width=q.width.median(),mean=p.mean()))
                policies={'approach':one}
                if coverage=='matched100':policies.update(reflect=-one,long=g.toward.to_numpy(),short=-g.toward.to_numpy(),outward=g.toward.to_numpy()*g.outward.to_numpy(),wait=one*0,**state_actions(g,clock))
                for latency in ((0,100,350) if coverage=='all_latencies' else (100,)):
                    for bank in (('real','mirror') if coverage=='matched100' else ('real',)):
                        a=g[f'{clock}_{bank}_pass_{latency}'].to_numpy();b=g[f'{clock}_{bank}_reflect_{latency}'].to_numpy()
                        for policy,choice in policies.items():
                            if bank=='mirror' and policy!='approach':continue
                            d=days(g,choice,a,b,calendar);rr,ww=metrics(d,dict(**tag,latency=latency,bank=bank,policy=policy));sums.extend(rr);all_weeks.extend(ww)
    pd.DataFrame(sums).to_csv(QUARTER/'accounts.csv',index=False);pd.concat(all_weeks).to_csv(QUARTER/'weeks.csv',index=False)
    pd.DataFrame(nulls).to_csv(QUARTER/'sign_controls.csv',index=False);pd.DataFrame(seeds).to_parquet(QUARTER/'sign_draws.parquet',index=False)
    pd.DataFrame(attrib).to_csv(QUARTER/'phase_side.csv',index=False)


if __name__=='__main__':run()
