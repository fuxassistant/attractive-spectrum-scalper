"""Refit the complete three-phase rule after sign-randomizing earlier and later executions."""
import numpy as np
import pandas as pd
from .phase_stress import panel,PHASE,CUTS
from .organizer import DEST
from .quarter_build import QUARTER
from .models import partition


def simulate(g,dates,design,draws,rng):
    n=len(g);v=g.toward.to_numpy();i_day=np.searchsorted(dates,g.date);phase=g.phase.to_numpy();train=g.date.to_numpy()<CUTS[-1]
    if design=='date_flip':keep=(rng.integers(2,size=(len(dates),draws))>0)[i_day]
    elif design=='independent':keep=rng.integers(2,size=(n,draws))>0
    else:
        keep=np.ones((n,draws),dtype=bool);week=pd.to_datetime(g.date).dt.to_period('W').astype(str)
        for _,p in g.groupby([week,'phase']):
            idx=p.index.to_numpy();s=v[idx];offsets=rng.integers(len(s),size=draws)
            shifted=s[(np.arange(len(s))[:,None]+offsets[None,:])%len(s)];keep[idx]=shifted==s[:,None]
    keep=np.column_stack([np.ones(n,dtype=bool),keep]);a=g.phase_end_real_pass_100.to_numpy();b=g.phase_end_real_reflect_100.to_numpy()
    pass_cash=np.where(keep,a[:,None],b[:,None]);reflect_cash=np.where(keep,b[:,None],a[:,None]);action=np.zeros_like(keep,dtype='int8');rules=[]
    for ph in PHASE:
        ii=np.flatnonzero(train&(phase==ph)&np.isfinite(a)&np.isfinite(b))[-20:];assert len(ii)==20
        pa=pass_cash[ii].mean(axis=0);re=reflect_cash[ii].mean(axis=0);direction=np.select([(pa>0)&(pa>=re),re>0],[1,-1],default=0);action[phase==ph]=direction;rules.append(direction)
    chosen=np.select([action==1,action==-1],[pass_cash,reflect_cash],default=0.);active=action!=0
    unavailable=active&~g.supported.to_numpy()[:,None];daily=np.zeros((len(dates),draws+1));bad=np.zeros_like(daily,dtype=int);orders=np.zeros_like(daily,dtype=int)
    np.add.at(daily,i_day,np.nan_to_num(chosen));np.add.at(bad,i_day,unavailable);np.add.at(orders,i_day,active);daily[bad>0]=np.nan
    timeline=pd.DataFrame({'date':dates,'split':[partition(x) for x in dates]});timeline['week']=pd.to_datetime(timeline.date).dt.to_period('W').astype(str)
    rows=[];raw=[]
    for split,p in timeline[timeline.split!='train'].groupby('split'):
        wk=[(len(x),daily[x.index].sum(axis=0)) for _,x in p.groupby('week')];w=np.vstack([z for _,z in wk]);five=np.array([k==5 for k,_ in wk]);med=np.nanmedian(w,axis=0)
        med5=np.nanmedian(w[five],axis=0);net=np.nansum(daily[p.index],axis=0);count=orders[p.index].sum(axis=0);known=np.isfinite(w).sum(axis=0);r=np.asarray(rules)
        for entry,ok in [('all',np.ones(draws,dtype=bool)),('similar_activity',(count[1:]>=.8*count[0])&(count[1:]<=1.2*count[0])),
                         ('same_active_phases',np.all((r[:,1:]!=0)==(r[:,0,None]!=0),axis=0))]:
            k=ok&np.isfinite(med[1:]);kk=ok&np.isfinite(med5[1:]);
            rows.append(dict(design=design,split=split,scope=entry,n=int(k.sum()),same_five_known=int(kk.sum()),
                      actual_median=med[0],median_null=np.median(med[1:][k]) if k.any() else np.nan,
                      q95=np.quantile(med[1:][k],.95) if k.any() else np.nan,as_good=int(sum(med[1:][k]>=med[0]-1e-8)),
                      actual_net=net[0],as_good_net=int(sum(net[1:][k]>=net[0]-1e-8)),actual_five=med5[0],
                      as_good_five=int(sum(med5[1:][kk]>=med5[0]-1e-8))))
        raw.append(pd.DataFrame(dict(design=design,split=split,seed=np.arange(-1,draws),median=med,five_median=med5,net=net,orders=count,known_weeks=known,
                           London=r[0],Overlap=r[1],NY=r[2])))
    return rows,pd.concat(raw,ignore_index=True)


def run():
    dates=np.array([p.stem for p in sorted(DEST.glob('*.parquet'))]);g=panel()['sampled','edge','paired'];out=[];raw=[]
    for i,design in enumerate(('independent','date_flip','week_phase_rotation')):
        sums,sim=simulate(g,dates,design,1024,np.random.default_rng(44291+i));out.extend(sums);raw.append(sim)
    data=pd.concat(raw,ignore_index=True);check=data[(data.seed==-1)&(data.split=='test')];assert np.allclose(check['median'],15.55) and np.allclose(check.net,164.2)
    pd.DataFrame(out).to_csv(QUARTER/'refit_null.csv',index=False);data.to_parquet(QUARTER/'refit_null_draws.parquet',index=False)


if __name__=='__main__':run()
