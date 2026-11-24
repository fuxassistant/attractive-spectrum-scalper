"""Independently check native five-second protection graphs and finite-horizon shaping identities."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .verify import Checks, NS, _sha


def proposed(now,stop,peak,risk):
    proposals=[stop,3,math.ceil(peak-.40*risk-1e-9),math.ceil(peak-.90*risk-1e-9),stop]
    legal=np.array([True,False,False,False,True]);seen=set()
    for k in (1,2,3):
        new=proposals[k]
        if new>stop and new<=now-1 and new not in seen:
            legal[k]=True;seen.add(new)
    return proposals,legal


def native_sequence(t,m,support,risk,start_stop,target,chooser):
    """A single continuously monitored tape, clock awards before expiring exits, and only causal submissions."""
    clock=0;end=540*NS;decision=5*NS;stop=start_stop;pending=None;close=None
    peak=0;worst=0;dd=0;trace=[]
    while clock<=support:
        j=t.searchsorted(clock,'right')-1;px=int(m[j]);peak=max(peak,px);worst=min(worst,px);dd=max(dd,peak-px)
        if clock==end or clock==close:return np.array([(px-3)/10.,-worst/10.,dd/10.,clock/NS,stop]),trace
        if close is None:
            if px<=stop or px>=target:
                close=min(end,clock+100_000_000);pending=None
            elif pending is not None and pending[0]==clock:
                if px>=pending[1]+1 and pending[1]>stop:stop=pending[1]
                pending=None
        if decision==clock and close is None:
            choices,ok=proposed(px,stop,peak,risk)
            # Each feature below is reconstructable even if the quote tape is cut at this instant.
            prefix=t[:j+1];prefix_m=m[:j+1];recent=[]
            for s in [2,5,15]:
                ix=prefix.searchsorted(max(0,clock-s*NS),'right')-1
                recent.append((px-prefix_m[ix])/risk)
            travel=np.abs(np.diff(prefix_m[ix:])).sum()/risk
            obs=np.array([(px-3)/risk,clock/NS,stop/risk,peak/risk,-worst/risk,dd/risk,(peak-px)/risk,
                          (target-px)/risk,*recent,travel])
            act=chooser(ok,len(trace));trace.append((act,ok,obs));decision+=5*NS
            if act==4:close=min(end,clock+100_000_000)
            elif act:pending=(clock+100_000_000,choices[act])
        clocks=[end]
        if close is not None:clocks.append(close)
        else:
            clocks.append(decision)
            if pending is not None:clocks.append(pending[0])
        if j+1<len(t):clocks.append(t[j+1])
        clock=min(v for v in clocks if v>clock)
    return np.full(5,np.nan),trace


@njit(cache=True)
def exact_dp(edges,cash,admitted,phi,risk):
    n=len(edges);v=np.full(n,-np.inf);shaped=np.full(n,-np.inf)
    known=0;ties_differ=0;error=0.
    for i in range(n-1,-1,-1):
        rawq=np.full(5,-np.inf);sq=np.full(5,-np.inf)
        for a in range(5):
            nxt=edges[i,a]
            if not admitted[i,a] or nxt < -1:continue
            if nxt==-1:
                u=cash[i,a,0]/risk[i]
                rawq[a]=u;sq[a]=u-phi[i]
            elif np.isfinite(v[nxt]):
                rawq[a]=v[nxt];sq[a]=shaped[nxt]+phi[nxt]-phi[i]
        v[i]=np.max(rawq);shaped[i]=np.max(sq)
        if np.isfinite(v[i]):
            known+=1;error=max(error,abs((v[i]-phi[i])-shaped[i]))
            for a in range(5):
                ties_differ+=int((rawq[a]>=v[i]-1e-7)!=(sq[a]>=shaped[i]-1e-7))
    return known,error,ties_differ


def verify(graph,paths,study,out):
    dates=sorted(json.loads((graph/'complete.json').read_text()))
    if max(dates)>='2026-03-01':raise ValueError('Training graph only')
    hashes=json.loads((graph/'complete.json').read_text()); c=Checks(); maxerr=0.;nknown=0;transitions=0;samples=[]
    policies={'hard':lambda mask,j:0,'close':lambda mask,j:4,
              'tight':lambda mask,j:2 if mask[2] else 0,
              'cycle_then_exit':lambda mask,j:4 if j>=7 else next((a for a in [(1,3,2)[j%3],3,1,0] if mask[a]),0)}
    for date in dates:
        file=graph/(date+'.npz');c('saved_day_identity',_sha(file)==hashes[date])
        with np.load(file) as a:
            x,mask,owners,nxt,terminal,roots,passive,ids,risk=(a[k] for k in ['x','mask','owner','next','end','roots','cash','entry_id','risk'])
        r=np.repeat(0.,len(roots));h=np.full((len(roots),5),np.nan)
        for i,start in enumerate(roots):
            node=start
            if node<0:h[i]=passive[i];continue
            while nxt[node,0]>=0:node=nxt[node,0]
            h[i]=terminal[node,0]
        if len(ids):
            pf=study/'days'/date/'outcomes.parquet'
            src=pd.read_parquet(pf,filters=[('policy_id','=',0)],columns=['entry_id','status','net','mae','giveback','hold_s']).set_index('entry_id').loc[ids]
            for k,name in enumerate(['net','mae','giveback','hold_s']):
                expected=src[name].where(~src.status.isin([0,3]),0. if k<3 else np.nan).to_numpy()
                c('native_hard_'+name,np.isclose(h[:,k],expected,rtol=0,atol=4e-5,equal_nan=True),dict(date=date))
        if len(x):
            live=nxt>=0;ii,aa=np.nonzero(live);child=nxt[ii,aa]
            c('strict_forward_clock',(x[child,1]>x[ii,1])&(owners[child]==owners[ii])); c('legal_and_censor_separate',np.array_equal(mask,nxt!=-3))
            c('hold_or_close_feasible',mask[:,0]&mask[:,4]);c('no_early_or_overdue_state',(x[:,1]>=5)&(x[:,1]<540))
            pot=np.clip(x[:,0].astype(float),-4.,4.);k,err,mismatch=exact_dp(nxt,terminal,mask,pot,risk[owners])
            c('shaped_all_argmax_sets',mismatch==0,dict(date=date,count=mismatch));c('all_state_value_shift',err<1e-8)
            maxerr=max(maxerr,err);nknown+=k;transitions+=int(mask.sum())
        if date not in ['2025-10-01','2025-12-19','2026-02-02'] or not len(x):continue
        frame=pd.read_parquet(paths/(date+'.parquet'));frame=frame.loc[frame.entry_mode.eq('return')].reset_index(names='packed_index')
        if not np.array_equal(frame.entry_id,ids):raise ValueError('Wrong native key order')
        with np.load(paths/(date+'.npz')) as p:
            raw_t,raw_m,sup,refs=(p[k] for k in ['t','mark','support','refs'])
        pos=np.flatnonzero(roots>=0);gen=np.random.default_rng(50318)
        select=np.unique(np.r_[gen.choice(pos,min(10,len(pos)),replace=False),np.unique(owners[mask[:,1:4].any(1)])[:5],owners[(nxt==-2).any(1)][:5]])
        for i in select:
            row=frame.iloc[i];j=int(row.packed_index);t=raw_t[refs[j]:refs[j+1]];m=raw_m[refs[j]:refs[j+1]]
            stop=round((row.stop_level-row.entry_price)*row.side*10);target=round((row.target_level-row.entry_price)*row.side*10)
            for name,choice in policies.items():
                terminal_ref,trace=native_sequence(t,m,sup[j],row.risk_unit*10,stop,target,choice)
                node=int(roots[i]);sum_f=0.;terminal_g=None;phi0=pot[node]
                for act,allowed,obs in trace:
                    if node<0:c('independent_path_length',False,dict(date=date,id=int(ids[i])));break
                    c('prefix_only_observables',np.isclose(obs,x[node,:12],atol=3e-5,rtol=2e-5))
                    c('prefix_only_allowed',allowed==mask[node]);next_i=nxt[node,act]
                    sum_f+=(pot[next_i] if next_i>=0 else 0.)-pot[node]
                    if next_i<0:terminal_g=terminal[node,act]
                    node=int(next_i)
                ctx=dict(date=date,policy=name,id=int(ids[i]))
                c('closed_graph_matches_native',terminal_g is not None and np.allclose(terminal_g,terminal_ref,equal_nan=True,atol=4e-5,rtol=1e-7),ctx)
                if np.isfinite(terminal_ref[0]):
                    c('sample_path_telescopes',abs(sum_f+phi0)<1e-8,ctx)
                samples.append(ctx)
    report={**c.record(),'dates':len(dates),'legal_transitions':transitions,'nodes_with_known_reachable_terminal':nknown,
        'max_exact_value_shift_error':maxerr,'selected_action_paths':samples,
        'scope':'Finite known-terminal graph optimum and sample-path accounting; exact invariance need not persist under FQI regression approximation.'}
    out.mkdir(parents=True,exist_ok=False);(out/'inposition_independent.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('graph',type=Path);p.add_argument('paths',type=Path);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=verify(a.graph,a.paths,a.study,a.out);print(json.dumps({k:v for k,v in r.items() if k!='selected_action_paths'},indent=2));raise SystemExit(r['status']!='PASS')
