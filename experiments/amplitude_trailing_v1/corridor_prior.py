"""Development-only comparison of fixed WAIT/mechanical action priors on causal corridors."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import NS, _sha

HERE=Path(__file__).resolve().parent
FOLDS=['2025-12','2026-01','2026-02']
MENU=np.array(list(product([1,2],[0,1],[1,2,3],[0,2])),dtype=int)
STATE_COUNT=28
STATE_GLOBAL=28
MARGIN=.05
PRIOR=np.full(25,.20/22)
PRIOR[0],PRIOR[1],PRIOR[2]=.50,.20,.10
MONEY,ADVERSE,DD,HOLD,SIDE,REASON,ENTRY=range(1,8)


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def read_x(folder,day):
    if day<'2025-10-01' or day>='2026-03-01':raise ValueError('Pre-March corridor only')
    with np.load(folder/(day+'.npz')) as f:
        t,x=f['time'],f['x']
    raw=x[:,1,0]; valid=np.isfinite(raw[:,0]);n=len(raw)
    width=np.searchsorted([1.5,3.],raw[:,0],side='right')
    life=np.where(raw[:,5]>=1,2,np.where(raw[:,6]>=2,1,0))
    displacement=.5*(raw[:,13]+raw[:,14])
    directional=(raw[:,18]>=.22)|(np.abs(displacement)>=.65)
    compression=(raw[:,15]>=.25)&(raw[:,17]<=.85)
    type_=np.where(directional,2,np.where(compression,1,0))
    state=np.where(valid,(width*3+life)*3+type_,27)
    w=x[:,MENU[:,0],MENU[:,1],0]
    available=np.column_stack([np.ones(n,dtype=bool),np.isfinite(w)])
    risk=np.column_stack([np.zeros(n),np.maximum(.5,.25*w)])
    if not np.all(np.diff(t)==180*NS) or not len(t)==401: raise ValueError('Unexpected scheduler')
    return t,state,available,risk


def read_y(folder,day):
    if day<'2025-10-01' or day>='2026-03-01':raise ValueError('Pre-March labels only')
    with np.load(folder/(day+'.npz')) as f:
        y=f['y']
    full=y[:,MENU[:,0],MENU[:,1],MENU[:,2],MENU[:,3],:]
    cash=np.full((len(y),1,8),np.nan,dtype=np.float32);cash[:,:,0]=4.;cash[:,:,1]=0.
    return np.concatenate([cash,full],axis=1)


def objective(labels,risk):
    net=labels[:,:,MONEY].astype(float)
    active=labels[:,:,0]==1
    penalty=.15*np.maximum(0.,labels[:,:,ADVERSE]-.75*risk)+.10*np.maximum(0.,labels[:,:,DD]-risk)
    return np.where(active,net-penalty,net)


def date_cells(state,available,utility):
    out=np.full((STATE_COUNT+1,len(PRIOR)),np.nan)
    for c in [*np.unique(state),STATE_GLOBAL]:
        which=np.ones(len(state),bool) if c==STATE_GLOBAL else state==c
        known=available[which]&np.isfinite(utility[which]);count=known.sum(0)
        out[c]=np.divide(np.where(known,utility[which],0.).sum(0),count,out=np.full(len(PRIOR),np.nan),where=count>0)
    return out


def fit(samples):
    daily=np.stack(samples)
    n=np.isfinite(daily).sum(0)
    mu=np.divide(np.nansum(daily,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
    ss=np.nansum((daily-mu)**2,axis=0)
    sd=np.sqrt(np.divide(ss,n-1,out=np.full(n.shape,np.nan),where=n>1))
    pooled=np.nan_to_num(sd[STATE_GLOBAL],nan=.15)
    pooled=np.maximum(pooled,.15)
    se=np.maximum(np.where(n>1,sd,pooled),.15)/np.sqrt(np.maximum(1,n))
    prior_mu=np.where(n>0,mu,mu[STATE_GLOBAL])
    anchor=(2*prior_mu[:,1]+prior_mu[:,2])/3
    anchor=np.where(np.isfinite(anchor),anchor,np.nan_to_num(np.nanmean(mu[STATE_GLOBAL,1:3]),nan=0.))
    base=np.nan_to_num(prior_mu,nan=0.)
    shrink=(n*base+8*anchor[:,None])/(n+8)
    penalty=.08*np.sqrt(8/(8+n))*np.log(PRIOR[0]/PRIOR[None,:])
    params={'plain':base-.5*se-MARGIN,'shrink_only':shrink-.5*se-MARGIN,
            'prior_only':base-.5*se-penalty-MARGIN,'combined':shrink-.5*se-penalty-MARGIN}
    params['global']=np.broadcast_to(params['plain'][STATE_GLOBAL],params['plain'].shape).copy()
    for name in params: params[name][:,0]=0.
    return params,n,base,se,anchor,penalty


def decisions(day,t,state,available,params,n):
    df=pd.DataFrame(dict(date=day,stamp=t,cell=state,phase=((t//NS-900)//180)%4,feasible_arms=available[:,1:].sum(1)))
    i=np.arange(len(t))
    for name,surface in params.items():
        s=np.where(available,surface[state],-np.inf)
        ids=s.argmax(1)
        df[name]=ids
        s[:,0]=-np.inf
        forced=np.where(available[:,1:].any(1),s.argmax(1),0)
        df['forced_'+name]=forced
        if name=='combined':
            peak=s[i,forced]
            s[i,forced]=-np.inf
            df['best_send_score']=np.where(forced>0,peak,np.nan)
            df['next_send_score']=np.where(np.isfinite(s.max(1)),s.max(1),np.nan)
            df['best_send_effective_dates']=n[state,forced]
    df['near_mechanical']=np.where(available[:,1],1,0)
    df['oco_mechanical']=np.where(available[:,2],2,0)
    df['wait']=0
    return df


def picked(y,ids): return y[np.arange(len(ids)),ids]


def accounts(ch,risk,y,availability,phase):
    value=picked(y,ch); g=np.arange(len(ch)); selected_risk=risk[g,ch]
    st=value[:,0];net=value[:,1];known=st!=2; complete=st==1;rr=selected_risk
    compstrict=complete&(net>=.5*rr-1e-6)&(value[:,ADVERSE]<=.75*rr+1e-6)&(value[:,DD]<=rr+1e-6)
    favorable=complete&(net>1e-6)&(value[:,ADVERSE]<=1.5*rr+1e-6)&(value[:,DD]<=2*rr+1e-6)
    if not np.all(availability[g,ch]): raise AssertionError('Unavailable order')
    outs=[]
    for p in range(4):
        m=phase==p
        outs.append(dict(phase=p,slots=m.sum(),eligible=(m&availability[:,1:].any(1)).sum(),send=(m&(ch>0)).sum(),
            fills=(m&np.isfinite(value[:,ENTRY])).sum(),known=(m&known).sum(),nonfill=(m&np.isin(st,[0,3])).sum(),
            complete=(m&complete).sum(),unknown=(m&~known).sum(),net=np.nansum(net[m]),
            stress_minus_R=np.nansum(net[m])-np.nansum(rr[m&~known]),strict=(m&compstrict).sum(),favorable=(m&favorable).sum(),
            total_mae=np.nansum(value[m&complete,ADVERSE]),total_giveback=np.nansum(value[m&complete,DD])))
    return outs


def paired(y,a,b,phase):
    aa=picked(y,a);bb=picked(y,b)
    delta=np.where(a==b,0.,aa[:,MONEY]-bb[:,MONEY])
    # One phase is one independent account. Each date contributes the mean across the four *raw phase totals*.
    return [dict(phase=i,known=np.count_nonzero(np.isfinite(delta[phase==i])),changed=np.count_nonzero((a!=b)&(phase==i)),
                 delta=np.nansum(delta[phase==i])) for i in range(4)]


def random_actions(feasible,send,date):
    # Same actual decisions to send, same number and eligibility of proposals. Only choice among proposals randomized.
    seed=int.from_bytes(hashlib.sha256(('corridor-action-placebo:'+date).encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    mask=feasible[:,1:].astype(int); choice=np.zeros((199,len(send)),int)
    for j in np.flatnonzero(send):
        options=np.flatnonzero(mask[j])+1
        choice[:,j]=rng.choice(options,size=199)
    return choice


def summarize(ledger,comparisons,placebo):
    a=pd.DataFrame(ledger);p=pd.DataFrame(comparisons);r=pd.DataFrame(placebo)
    rows=[];pairs=[];random=[]
    r_daily=r.groupby(['date','classifier','seed'],as_index=False).agg(account_net=('net','mean'),paired_delta=('delta','mean'))
    for m in [*FOLDS,'all']:
        aa=a if m=='all' else a[a.date.str.startswith(m)]
        pp=p if m=='all' else p[p.date.str.startswith(m)]
        rr=r_daily if m=='all' else r_daily[r_daily.date.str.startswith(m)]
        for role,g in aa.groupby('role'):
            daily=g.groupby('date').mean(numeric_only=True)
            observed=daily.net.to_numpy()
            rows.append(dict(month=m,role=role,dates=len(daily),grid_all_phases=g.slots.sum(),
                eligible_all_phases=g.eligible.sum(),sends_all_phases=g.send.sum(),completed_all_phases=g.complete.sum(),
                net_account_total=observed.sum(),net_account_mean=observed.mean(),median_day=np.median(observed),
                q10_observed_day=np.quantile(observed,.1),unknown_all_phases=g.unknown.sum(),
                nonfill_all_phases=g.nonfill.sum(),fills_all_phases=g.fills.sum(),strict_all_phases=g.strict.sum(),
                favorable_all_phases=g.favorable.sum(),mean_daily_mae_exposure=daily.total_mae.mean(),
                mean_daily_giveback_exposure=daily.total_giveback.mean(),stress_minus_R_account_total=daily.stress_minus_R.sum()))
        for (role,control),g in pp.groupby(['policy','control']):
            d=g.groupby('date').delta.mean().to_numpy();rng=np.random.default_rng(9127)
            z=d[rng.integers(0,len(d),(6000,len(d)))].mean(1);lo,hi=np.quantile(z,[.025,.975])
            pairs.append(dict(month=m,policy=role,control=control,dates=len(d),
                changed=g.changed.sum(),known_pairs=g.known.sum(),account_delta=d.sum(),mean_daily_delta=d.mean(),
                date_ci_low=lo,date_ci_high=hi))
        for role,g in rr.groupby('classifier'):
            d=g.groupby('seed').agg(net=('account_net','sum'),diff=('paired_delta','sum'))
            random.append(dict(month=m,role=role,seeds=len(d),null_q025=d.net.quantile(.025),null_median=d.net.median(),
                null_q975=d.net.quantile(.975),paired_delta_median=d['diff'].median(),
                false_action_tail=(1+int((d['diff']<=1e-8).sum()))/(1+len(d))))
    return a,p,r,pd.DataFrame(rows),pd.DataFrame(pairs),pd.DataFrame(random)


def run(folder,out):
    protocol_path=HERE/'corridor_prior_protocol.json';cfg=json.loads(protocol_path.read_text())
    upstream=json.loads((folder/'protocol.json').read_text());manifest=json.loads((folder/'complete.json').read_text())
    dates=sorted(manifest)
    if dates!=upstream['dates'] or max(dates)>='2026-03-01' or min(dates)<'2025-10-01':raise ValueError('Development corpus only')
    out.mkdir(parents=True,exist_ok=False)
    menu=[dict(id=i+1,scale_s=upstream['scales'][v[0]],tilted=bool(v[1]),tactic=int(v[2]),
               side_rule='near' if v[3]==0 else 'oco',prior=PRIOR[i+1]) for i,v in enumerate(MENU)]
    write(out/'contract.json',{'experiment':cfg,'protocol':_sha(protocol_path),'code':_sha(Path(__file__)),
              'corpus_id':_sha(folder/'complete.json'),'source_contract':_sha(folder/'protocol.json'),
              'actions':menu,'prior_wait':PRIOR[0],'dates':dates})
    ledger=[];comparisons=[];placebo=[];obs=[];history={}
    for month in FOLDS:
        train=[d for d in dates if d<month+'-01'];test=[d for d in dates if d.startswith(month)]
        if max(train)>=min(test): raise ValueError('Date order error')
        for d in train:
            if d not in history:
                _,s,feas,risk=read_x(folder,d);y=read_y(folder,d)
                history[d]=date_cells(s,feas,objective(y,risk))
        params,n,base,se,anchor,penalty=fit([history[d] for d in train]);all_x={};choices=[]
        for date in test:
            xx=read_x(folder,date);all_x[date]=xx
            p=decisions(date,*xx[:3],params,n)
            if not p.stamp.is_monotonic_increasing:raise ValueError('Unordered forecast')
            choices.append(p)
        blocks=pd.concat(choices,ignore_index=True)
        pred=out/('decisions_'+month+'.parquet');blocks.to_parquet(pred,index=False)
        surf=out/('policy_surfaces_'+month+'.npz')
        np.savez_compressed(surf,effective_days=n,plain_mean=base,standard_error=se,mechanical_anchor=anchor,
                            prior_penalty=penalty,**{'score_'+k:v for k,v in params.items()})
        write(out/('sealed_'+month+'.json'),dict(first_training_date=train[0],last_training_date=train[-1],
              training_days=len(train),test_dates=test,decisions_sha256=_sha(pred),date_surface_sha256=_sha(surf)))
        for date,df in pd.read_parquet(pred).groupby('date',sort=True):
            df=df.reset_index(drop=True);t,s,feas,risk=all_x[date]; y=read_y(folder,date);phase=df.phase.to_numpy()
            history[date]=date_cells(s,feas,objective(y,risk))
            if not np.array_equal(t,df.stamp) or not np.all((y[:,:,0]!=4)[:,1:]==feas[:,1:]):raise ValueError('Sealed action/support mismatch')
            roles=[*params,*['forced_'+k for k in params],'near_mechanical','oco_mechanical','wait']
            for role in roles:
                selected=df[role].to_numpy()
                ledger.extend(dict(date=date,role=role,**a) for a in accounts(selected,risk,y,feas,phase))
            for role,controls in [('combined',['plain','prior_only','shrink_only','global','near_mechanical','oco_mechanical','wait']),
                                  ('forced_combined',['forced_plain','forced_prior_only','forced_shrink_only','forced_global','near_mechanical','oco_mechanical','wait'])]:
                primary=df[role].to_numpy()
                for control in controls:
                    comparisons.extend(dict(date=date,policy=role,control=control,**a) for a in paired(y,primary,df[control].to_numpy(),phase))
                ra=random_actions(feas,primary>0,date)
                ii=np.arange(len(df));nets=y[ii[None,:],ra,MONEY];pn=picked(y,primary)[:,MONEY]
                delta=np.where(ra==primary[None,:],0.,pn[None,:]-nets)
                for ph in range(4):
                    sums=np.nansum(nets[:,phase==ph],axis=1);diff=np.nansum(delta[:,phase==ph],axis=1)
                    placebo.extend(dict(date=date,classifier=role,phase=ph,seed=j,net=float(v),delta=float(diff[j])) for j,v in enumerate(sums))
            obs.extend(dict(date=date,phase=int(k),slots=len(g),eligible=int((g.feasible_arms>0).sum()),
                positive_send=int((g.combined>0).sum()),mean_support_on_available=g.loc[g.feasible_arms>0,'best_send_effective_dates'].mean(),
                below_8_days=int(((g.feasible_arms>0)&(g.best_send_effective_dates<8)).sum()),
                maximum_send_score=g.best_send_score.max()) for k,g in df.groupby('phase'))
    a,p,r,summary,evidence,rnd=summarize(ledger,comparisons,placebo)
    for frame,name in [(a,'date_phases'),(p,'paired_date_phases'),(summary,'summary'),(evidence,'paired_date_intervals'),
                       (rnd,'matched_random_summary'),(pd.DataFrame(obs),'prior_effective_dates')]:
        frame.to_csv(out/(name+'.csv'),index=False)
    r.to_parquet(out/'matched_random_date_phases.parquet',index=False)
    selected=summary[(summary.role=='combined')&(summary.month!='all')]
    rel=evidence[(evidence.policy=='combined')&(evidence.month=='all')&evidence.control.isin(['wait','plain'])]
    gates=dict(monthly_absolute_positive=bool(selected.net_account_total.gt(0).all()),
               monthly_30_fills_equivalent=bool((selected.completed_all_phases/4>=30).all()),
               lower_date_ci_positive_wait_plain=bool(rel.date_ci_low.gt(0).all()),
               matched_random_tail_lt_05=bool(rnd.loc[(rnd.role=='combined')&(rnd.month=='all'),'false_action_tail'].iloc[0]<.05))
    result=dict(outcome='ALLOW_NEXT_STAGE' if all(gates.values()) else 'STOP_BEFORE_MARCH',gate=gates,
                last_market_date=dates[-1],days=len(dates),files={f.name:_sha(f) for f in out.iterdir() if f.is_file()})
    write(out/'receipt.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();print(run(a.study,a.out)['outcome'])
