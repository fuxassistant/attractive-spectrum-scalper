"""Causal asymmetric veto of one OCO edge from prior, settled same-day outcomes."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .verify import NS, _sha

HERE=Path(__file__).resolve().parent
# mask 0 wait, 1 long, 2 short, 3 race. Actual selection is resolved after the decision.
STATUS,NET,RISK,ENTRY,EXIT,WHY,STRICT,FAVOR,MAE,DD=range(10)
ACT,SIDE,CODE,PNL,MATURE,NL,NSHORT,LGAIN,SGAIN,LAGE,SAGE,LVETO,SVETO=range(13)


@dataclass(frozen=True)
class Policy:
    name:str
    n:int=3
    losses:int=2
    mode:int=0  # 0 individual side, 1 veto both, 2 pooled, 3 opposite, 4 always, 5 cash
    minutes:int=90
    shadow:bool=False
    stopped:bool=False


POLICIES=[Policy('primary'),Policy('oco',mode=4),Policy('wait',mode=5),Policy('veto_game',mode=1),
          Policy('pooled',mode=2),Policy('opposite',mode=3),Policy('one',1,1),Policy('two',2,2),
          Policy('five',5,3),Policy('primary_3h',minutes=180),Policy('hard_stop_only',stopped=True),
          Policy('observed_both_shadows',shadow=True),Policy('shadow_veto_game',mode=1,shadow=True)]


def pack(root,date):
    if date<'2025-10-01' or date>='2026-03-01':
        raise ValueError('Development before March only')
    d=root/'days'/date
    x=pd.read_parquet(d/'origins.parquet',columns=['origin_id','decision_ns','segment','eligible'])
    if x.origin_id.duplicated().any() or len(x)!=101 or not np.all(np.diff(x.decision_ns)==720*NS):
        raise ValueError('Unexpected or overlapping scheduler')
    rows=x[['origin_id']].assign(i=np.arange(len(x)))
    t=x.decision_ns.to_numpy(dtype='int64'); segment=x.segment.to_numpy(dtype='int64'); allow=x.eligible.to_numpy()
    arrays=np.full((2,len(x),2,10),np.nan,dtype=np.float64)
    if (d/'entries.parquet').exists():
        e=pd.read_parquet(d/'entries.parquet',columns=['origin_id','side','entry_id','entry_mode','risk_unit'])
        y=pd.read_parquet(d/'outcomes.parquet',filters=[('policy_id','=',0)],columns=['entry_id','status','net','reason',
            'entry_offset_ns','exit_offset_ns','strict_ok','favorable_ok','mae','giveback'])
        f=e.merge(y,on='entry_id',validate='one_to_one').merge(rows,on='origin_id',validate='many_to_one')
        n=f.i.to_numpy();g=f.entry_mode.eq('touch').to_numpy(dtype=int);s=f.side.eq(-1).to_numpy(dtype=int)
        cols=['status','net','risk_unit','entry_offset_ns','exit_offset_ns','reason','strict_ok','favorable_ok','mae','giveback']
        arrays[g,n,s,:]=f[cols].to_numpy(dtype=float,na_value=np.nan)
        if (f.exit_offset_ns>=720*NS).any() or ((f.exit_offset_ns>=0)&(f.exit_offset_ns<f.entry_offset_ns)).any():
            raise ValueError('A trade straddled a new decision/closed before fill')
    if np.any(np.isfinite(arrays[:,:,:,STATUS])!=allow[None,:,None]):
        raise ValueError('Incomplete action set')
    return t,segment,allow,arrays


@njit(cache=True)
def route(pair,mask):
    # -1 no observed fill, -2 unknown before entry, -3 intentional wait/tie.
    if mask==0: return -3
    if mask==1: return 0
    if mask==2: return 1
    a,b=pair[0,ENTRY],pair[1,ENTRY]
    if a>=0 and b>=0:
        return 0 if a<b else 1 if b<a else -3
    if a>=0: return 0
    if b>=0: return 1
    return -2 if pair[0,STATUS]==2 or pair[1,STATUS]==2 else -1


@njit(cache=True)
def choose_outcome(pair,mask):
    ix=route(pair,mask)
    if ix>=0:
        code=int(pair[ix,STATUS]);net=pair[ix,NET] if code==1 else np.nan if code==2 else 0.
    else:
        code=2 if ix==-2 else 4 if mask==0 else 0
        net=np.nan if code==2 else 0.
    return ix,code,net


@njit(cache=True)
def recent(now,direction,n,losses,span,pooled,stopped,head,side_hist,when,score,hard):
    count=0;neg=0;total=0.;latest=-1
    for i in range(head-1,-1,-1):
        age=now-when[i]
        # One physical game is over before the next grid. Shadow inputs are appended by completion time.
        if age>=span: break
        if age<=0 or (not pooled and side_hist[i]!=direction): continue
        if count==0: latest=age
        total+=score[i]; count+=1;neg+=int(hard[i] if stopped else score[i]<0)
        if count==n: break
    return count,total,latest,count==n and neg>=losses and total<0


@njit(cache=True)
def play(t,seg,allow,arr,n,losses,mode,span,shadow,stopped,flip):
    d=np.full((len(t),13),np.nan)
    when=np.zeros(2*len(t),dtype=np.int64);side_hist=np.zeros(2*len(t),dtype=np.int64)
    score=np.zeros(2*len(t));hard=np.zeros(2*len(t),dtype=np.bool_);head=0
    for i in range(len(t)):
        if i==0 or seg[i]<0 or seg[i]!=seg[i-1]: head=0
        if not allow[i]:
            d[i,ACT],d[i,SIDE],d[i,CODE],d[i,PNL]=0,-1,5,0.
            continue
        now=t[i]; pair=arr[i]
        nl,pl,al,vl=recent(now,0,n,losses,span,mode==2,stopped,head,side_hist,when,score,hard)
        ns,ps,aa,vs=recent(now,1,n,losses,span,mode==2,stopped,head,side_hist,when,score,hard)
        mask=(1-int(vl))+2*(1-int(vs))
        if mode==1: mask=0 if (vl or vs) else 3
        if mode==3: mask=(1-int(vs))+2*(1-int(vl))
        if mode==4: mask=3
        if mode==5: mask=0
        ix,code,net=choose_outcome(pair,mask)
        d[i,ACT],d[i,SIDE],d[i,CODE],d[i,PNL]=mask,ix,code,net
        d[i,NL],d[i,NSHORT],d[i,LGAIN],d[i,SGAIN],d[i,LAGE],d[i,SAGE]=nl,ns,pl,ps,al/NS if al>=0 else -1,aa/NS if aa>=0 else -1
        d[i,LVETO],d[i,SVETO]=vl,vs
        if ix>=0 and code==1: d[i,MATURE]=pair[ix,EXIT]
        prior=0 if pair[0,EXIT]<=pair[1,EXIT] else 1
        for j in range(2):
            leg=prior if j==0 else 1-prior
            if pair[leg,STATUS]!=1 or (not shadow and leg!=ix): continue
            stamp=now+np.int64(pair[leg,EXIT]);when[head]=stamp
            side_hist[head]=1-leg if flip[i] else leg
            score[head]=pair[leg,NET]/pair[leg,RISK];hard[head]=pair[leg,WHY]==4;head+=1
    return d


def replay(t,seg,allow,arr,policy,flip=None):
    if flip is None: flip=np.zeros(len(t),dtype=bool)
    return play(t,seg,allow,arr,policy.n,policy.losses,policy.mode,policy.minutes*60*NS,policy.shadow,policy.stopped,flip)


def summarize(day,mode,name,result,arr,eligible):
    act=result[:,ACT];side=result[:,SIDE].astype(int);code=result[:,CODE];net=result[:,PNL];known=~np.isnan(net)
    cells=np.arange(len(result)); chosen=arr[cells,np.maximum(0,side)]
    filled=(side>=0) & (chosen[:,ENTRY]>=0);comp=code==1;unk=code==2
    risk=np.where(eligible,arr[:,0,RISK],0.)
    return dict(date=day,entry_mode=mode,role=name,grid=len(result),eligible=int(eligible.sum()),known=int(known.sum()),
        unavailable=int((~eligible).sum()),game_wait=int(((act==0)&eligible).sum()),one_arm=int(((act==1)|(act==2)).sum()),
        long_on_short_off=int((act==1).sum()),short_on_long_off=int((act==2).sum()),two_arms=int((act==3).sum()),
        sends=int((act>0).sum()),known_nonfills=int(((act>0)&np.isin(code,[0,3])).sum()),
        filled=int(filled.sum()),complete=int(comp.sum()),unknown=int(unk.sum()),unknown_filled=int((unk&filled).sum()),
        net=float(np.nansum(net)),mean_per_known_grid=float(np.nansum(net)/known.sum()),
        stress_minus_R_per_grid=float((np.nansum(net)-risk[unk].sum())/len(net)),
        strict=int(np.sum(comp&(chosen[:,STRICT]==1))),favorable=int(np.sum(comp&(chosen[:,FAVOR]==1))),
        mae_total=float(np.nansum(chosen[comp,MAE])),giveback_total=float(np.nansum(chosen[comp,DD])),
        mature_long=int((result[:,NL]>=3).sum()),mature_short=int((result[:,NSHORT]>=3).sum()))


def paired(a,b):
    diff=a[:,PNL]-b[:,PNL]
    # A known fill clock and side also identify an identical censored physical position.
    same=(a[:,ACT]==b[:,ACT])|((a[:,SIDE]==b[:,SIDE])&(a[:,SIDE]>=0))
    diff[same]=0
    ok=np.isfinite(diff)
    return int(ok.sum()),float(diff[ok].sum()),float(diff[ok].mean())


def randomized_equal_activity(t,allow,arr,outcome):
    # Exact expected result if active arm masks are shuffled only among eligible slots within the same date and UTC hour.
    sums=np.zeros(3); count=0
    for hour in np.unique(t//(3600*NS)):
        use=np.flatnonzero(allow & (t//(3600*NS)==hour))
        if not len(use): continue
        count+=len(use)
        masks=outcome[use,ACT].astype(int)
        for mask in np.unique(masks):
            rate=np.count_nonzero(masks==mask)/len(masks)
            for j in use:
                ix,code,net=choose_outcome(arr[j],int(mask))
                same=mask==outcome[j,ACT] or (ix>=0 and ix==outcome[j,SIDE])
                diff=0. if same else outcome[j,PNL]-net
                if np.isfinite(diff): sums[0]+=rate;sums[1]+=rate*diff
                sums[2]+=rate*int(mask>0)
    sums[0]+=len(allow)-count
    return sums


def split_dates(days):
    return {'oct_nov':[d for d in days if d<'2025-12-01'],
            **{m:[d for d in days if d[:7]==m] for m in ['2025-12','2026-01','2026-02']},
            'dec_feb':[d for d in days if d>='2025-12-01']}


def date_ci(values):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(5144)
    idx=rng.integers(0,len(values),size=(5000,len(values)))
    return np.quantile(values[idx].mean(1),[.025,.975])


def run(root,out):
    cfg=HERE/'side_memory_protocol.json';contract=json.loads(cfg.read_text())
    study=json.loads((root/'protocol.json').read_text())
    dates=[d for d in study['dates'] if '2025-10-01'<=d<'2026-03-01']
    if not dates or dates!=sorted(set(dates)): raise ValueError('Invalid date order')
    out.mkdir(parents=True,exist_ok=False)
    write=lambda p,v:p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8')
    write(out/'contract.json',{'details':contract,'sha256':_sha(cfg),'code_sha256':_sha(Path(__file__)),
          'upstream':_sha(root/'receipt.json'),'consumed_dates':dates,'fixed_policies':[p.__dict__ for p in POLICIES]})
    accounts=[];pairs=[];seeds=[];audit=[];decisions=[];windows=[]
    for date in dates:
        t,seg,allow,both=pack(root,date)
        for m,arr in zip(['return','touch'],both):
            byrole={p.name:replay(t,seg,allow,arr,p) for p in POLICIES}
            primary=byrole['primary'];oco=byrole['oco']; reference=byrole['wait']
            for name,y in byrole.items():
                accounts.append(summarize(date,m,name,y,arr,allow))
                for label,base in [('primary',primary),('oco',oco),('wait',reference)]:
                    if label=='primary':
                        k,u,mean=paired(primary,y); first,second=label,name
                    elif name=='primary':
                        continue
                    else:
                        k,u,mean=paired(y,base);first,second=name,label
                    pairs.append(dict(date=date,entry_mode=m,policy=first,control=second,known=k,delta=u,mean_per_paired=mean))
                if name in ('primary','oco','veto_game','pooled','opposite','observed_both_shadows'):
                    dec=pd.DataFrame(y,columns=['mask','resolved_arm','status','net','exit_offset_ns','long_count','short_count',
                           'long_gain_in_R','short_gain_in_R','long_age_s','short_age_s','long_impaired','short_impaired'])
                    dec['date'],dec['decision_ns'],dec['segment'],dec['role'],dec['entry_mode']=date,t,seg,name,m
                    decisions.append(dec)
            n,delta,sent=randomized_equal_activity(t,allow,arr,primary)
            if abs(sent-np.sum(primary[:,ACT]>0))>1e-6:
                raise ValueError('Activity-matched control failed')
            pairs.append(dict(date=date,entry_mode=m,policy='primary',control='matched_masks_within_hour',known=n,delta=delta,mean_per_paired=delta/n))
            one=allow & np.isin(primary[:,ACT],[1,2])
            changed=one & (primary[:,SIDE]!=oco[:,SIDE])
            opposite_fill=changed & (primary[:,CODE]==1)
            windows.append(dict(date=date,entry_mode=m,one_veto=int(one.sum()),
               oco_skipped_would_lose=int((changed&(oco[:,CODE]==1)&(oco[:,PNL]<0)).sum()),
               oco_skipped_would_win=int((changed&(oco[:,CODE]==1)&(oco[:,PNL]>0)).sum()),
               oco_skipped_break_even=int((changed&(oco[:,CODE]==1)&(oco[:,PNL]==0)).sum()),
               replaced_by_other_fill=int(opposite_fill.sum()),replaced_other_net=float(np.nansum(primary[opposite_fill,PNL])),
               unresolved_swaps=int((changed & ((primary[:,CODE]==2)|(oco[:,CODE]==2))).sum())))
            for seed in range(199):
                token=f'side-label-permutation:{date}:{seed}'.encode()
                rr=np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8],'little'))
                flip=rr.integers(0,2,size=len(t),dtype='int8').astype(bool)
                y=replay(t,seg,allow,arr,POLICIES[0],flip)
                k,u,mean=paired(y,oco)
                seeds.append(dict(date=date,entry_mode=m,seed=seed,known=k,delta=u,mean_per_paired=mean,
                                  observed_net=float(np.nansum(y[:,PNL])),single=int(np.isin(y[:,ACT],[1,2]).sum())))
            audit.append(dict(date=date,entry_mode=m,admissible=int(allow.sum()),known_primary=int(np.isfinite(primary[:,PNL]).sum()),
               ready_long=int((primary[:,NL]>=3).sum()),ready_short=int((primary[:,NSHORT]>=3).sum()),
               one_arm=int(one.sum()),seg_resets=int(np.count_nonzero(np.diff(seg)))))
    accounts,pairs,seeds,windows=map(pd.DataFrame,[accounts,pairs,seeds,windows])
    # Some controls are themselves baseline roles; there is one logical pair per date/mode/name.
    pairs=pairs.drop_duplicates(['date','entry_mode','policy','control'])
    summary=[]; intervals=[];placebos=[]
    for label,in_dates in split_dates(dates).items():
        aa=accounts.loc[accounts.date.isin(in_dates)]; pp=pairs.loc[pairs.date.isin(in_dates)];z=seeds.loc[seeds.date.isin(in_dates)]
        for (m,name),g in aa.groupby(['entry_mode','role']):
            sums=g.select_dtypes('number').sum().to_dict()
            sums['mean_per_known_grid']=g.mean_per_known_grid.mean();sums['stress_minus_R_per_grid']=g.stress_minus_R_per_grid.mean()
            summary.append(dict(split=label,dates=len(g),entry_mode=m,role=name,**sums))
        for (m,role,ctrl),g in pp.groupby(['entry_mode','policy','control']):
            lo,hi=date_ci(g.mean_per_paired)
            intervals.append(dict(split=label,dates=len(g),entry_mode=m,policy=role,control=ctrl,
                paired_known=g.known.sum(),delta=g.delta.sum(),mean_per_paired=g.mean_per_paired.mean(),date_ci_low=lo,date_ci_high=hi))
        for m,g in z.groupby('entry_mode'):
            distribution=g.groupby('seed').mean_per_paired.mean()
            observed=pp[(pp.entry_mode==m)&(pp.policy=='primary')&(pp.control=='oco')].mean_per_paired.mean()
            tail=(1+np.count_nonzero(distribution.to_numpy()>=observed-1e-12))/(len(distribution)+1)
            placebos.append(dict(split=label,entry_mode=m,seeds=len(distribution),primary_delta=observed,placebo_q025=distribution.quantile(.025),
                                 placebo_median=distribution.median(),placebo_q975=distribution.quantile(.975),empirical_tail=tail))
    s,c,placebo=map(pd.DataFrame,[summary,intervals,placebos])
    d=s[s.entry_mode.eq('return')&s.split.isin(['2025-12','2026-01','2026-02'])&s.role.eq('primary')]
    ee=c[c.entry_mode.eq('return')&c.policy.eq('primary')&c.control.isin(['wait','oco'])]
    gate=dict(monthly_25_one_arm=bool(d.one_arm.ge(25).all()),monthly_positive_absolute_and_vs_oco=bool(ee[ee.split.isin(d.split)].mean_per_paired.gt(0).all()),
              pooled_lower_ci_positive_vs_wait_and_oco=bool(ee[ee.split.eq('dec_feb')].date_ci_low.gt(0).all()),
              label_placebo_tail_lt_05=bool(placebo.loc[(placebo.split=='dec_feb')&(placebo.entry_mode=='return'),'empirical_tail'].iloc[0]<.05))
    for frame,name in [(accounts,'date_accounts'),(pairs,'date_comparisons'),(windows,'displaced_legs'),(s,'summary'),(c,'paired_date_intervals'),
                       (placebo,'direction_label_placebo'),(pd.DataFrame(audit),'mature_observation_census')]:
        frame.to_csv(out/(name+'.csv'),index=False)
    pd.concat(decisions,ignore_index=True).to_parquet(out/'decisions_and_observed_outcomes.parquet',index=False)
    seeds.to_parquet(out/'label_placebo_by_date.parquet',index=False)
    receipt=dict(result='ELIGIBLE_FOR_NEW_VALIDATION' if all(gate.values()) else 'STOP_BEFORE_MARCH',gates=gate,
                 last_market_date=dates[-1],date_count=len(dates),files={p.name:_sha(p) for p in out.iterdir()})
    write(out/'receipt.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();print(run(a.study,a.out)['result'])
