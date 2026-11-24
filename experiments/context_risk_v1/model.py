"""Risk scoring reads only entry context and mature, clustered shadow outcomes."""
from __future__ import annotations
import numpy as np
import pandas as pd
from spectrum.canon import load_canon

NS=10**9
CONTEXT=['date','entry_ns','family','scale','session','geometry','flow']


def contextualize(frame, dates):
    d=frame.copy()
    parts=d.scenario.str.split(':')
    d['scale']=parts.str[0];d['family']=parts.str[1]
    canon=load_canon()
    t=d.entry_ns.to_numpy(np.int64)
    london=canon.sessions['london'].contains(t);ny=canon.sessions['new_york'].contains(t)
    d['session']=np.select([london&ny,london&~ny,ny&~london],[2,1,3],default=0).astype(np.int64)
    d['day']=d.date.map({x:i for i,x in enumerate(dates)}).astype(np.int64)
    d['block']=d.day*4+d.session
    # Both operands are structural quantities available at entry, not future MFE.
    potential=d.structure/np.maximum(d.h,.1)
    d['geometry']=np.select([potential<2,potential<4],[0,1],default=2).astype(np.int64)
    if 'flow' not in d:d['flow']=-2  # explicit missing, not neutral aggressor flow
    return d


def make_episodes(frame,cfg):
    """Sibling exits of the same setup count once, after all outcomes mature.

    Equal maturity horizon prevents preferential early learning from short exits.
    Unresolved outcomes are masked, not treated as losses or as free exits.
    """
    d=frame.copy()
    d['available_ns']=np.maximum(d.exit_available_ns,
        d.entry_ns+int(cfg['common_maturity_seconds']*NS))
    # Include latency after the common 40-minute horizon as well.
    latency=(d.exit_available_ns-d.exit_ns).to_numpy(np.int64)
    d['available_ns']=np.maximum(d.available_ns,d.entry_ns+int(cfg['common_maturity_seconds']*NS)+latency)
    raw=d.net.to_numpy()/np.maximum(d.risk.to_numpy(),cfg['risk_floor'])
    d['utility']=np.clip(raw,-cfg['utility_clip_R'],cfg['utility_clip_R'])
    d['tail']=np.clip(-raw,0,20)
    keys=['date','entry_ns','side','family','scale','session','geometry']
    groups=d.groupby(keys,sort=False,observed=True)
    e=groups.agg(available_ns=('available_ns','max'),utility=('utility','mean'),tail=('tail','max'),
        day=('day','first'),block=('block','first'),flow=('flow','first'),
        observed=('outcome_observed','all'),siblings=('net','size')).reset_index()
    return e.loc[e.observed].sort_values('available_ns',kind='stable').reset_index(drop=True)


def summarize(values, weights, days):
    if not len(values):return dict(mean=0.,se=1.,neff=0.,n=0,days=0)
    sw=weights.sum();mu=float(np.dot(weights,values)/sw)
    neff=float(sw*sw/np.dot(weights,weights))
    # Prevent sibling/within-day clusters creating arbitrarily strong confidence.
    nd=len(np.unique(days));effective=min(neff,max(1,nd*4))
    variance=float(np.dot(weights,(values-mu)**2)/sw)
    se=np.sqrt(max(variance,.25)/effective)
    return dict(mean=mu,se=float(se),neff=neff,n=len(values),days=nd)


def multiplier(mu,se):
    if mu>=0:return 1.
    return .25 if mu+se<0 else .5


def score_entries(entries,episodes,cfg):
    """No target columns from the queried entries are inspected."""
    x=entries.sort_values(['entry_ns','scenario']).copy().reset_index(drop=True)
    e=episodes.sort_values('available_ns',kind='stable').reset_index(drop=True)
    av=e.available_ns.to_numpy(np.int64)
    # Hot delayed control gives every outcome one additional trading day of lag.
    eday=e.day.to_numpy();utility=e.utility.to_numpy();tail=e['tail'].to_numpy()
    midnight_by_day={int(row.day):int(pd.Timestamp(row.date,tz='UTC').value)
                     for row in e[['day','date']].drop_duplicates().itertuples(index=False)}
    efam=e.family.to_numpy();escale=e.scale.to_numpy();esess=e.session.to_numpy()
    egeo=e.geometry.to_numpy();eflow=e.flow.to_numpy();eblock=e.block.to_numpy()
    rows=[]
    for r in x.itertuples(index=False):
        end=np.searchsorted(av,r.entry_ns,side='right')
        base=np.arange(end)
        base=base[(eday[:end]>=r.day-cfg['long_memory_days']) &
            (efam[:end]==r.family)&(escale[:end]==r.scale)]
        w=2.**(-(r.day-eday[base])/cfg['long_half_life_days'])
        parent=summarize(utility[base],w,eday[base])
        loc=base[(esess[base]==r.session)&(egeo[base]==r.geometry)]
        lw=2.**(-(r.day-eday[loc])/cfg['long_half_life_days'])
        local=summarize(utility[loc],lw,eday[loc])
        supported=parent['n']>=cfg['parent_min_episodes'] and parent['days']>=3
        local_supported=local['n']>=cfg['context_min_episodes'] and local['days']>=3
        prior=cfg['prior_strength']
        estimate=parent['mean'];se=parent['se']
        if local_supported:
            alpha=local['neff']/(local['neff']+prior)
            estimate=alpha*local['mean']+(1-alpha)*parent['mean']
            se=max(local['se'],parent['se']*.5)
        context_mult=multiplier(estimate,se) if supported else 1.
        row=dict(parent_n=parent['n'],local_n=local['n'],local_days=local['days'],
            parent_mean_R=parent['mean'],context_mean_R=estimate,context_se_R=se,
            context_supported=supported,local_supported=local_supported,
            context20=context_mult,tail20=1.,max_used_feedback_ns=int(av[base].max()) if len(base) else -1)
        if supported:
            # Tail estimate is capped at neutral: risk cannot increase above cap2.
            row['tail20']=1/max(1.,float(np.quantile(tail[base],.95)))
        for name in ['hot2','previous_session','hot2_flow','hot2_daylag']:
            recent=base[eday[base]>=r.day-cfg['recent_previous_days']]
            if name=='previous_session':
                # The immediately preceding scheduled block, not the last old
                # block in which this family happened to have observations.
                previous=r.day*4+r.session-1 if r.session>=2 else (r.day-1)*4+3
                recent=base[(eblock[base]==r.block)|(eblock[base]==previous)]
            elif name=='hot2_daylag':
                # Same wall clock on the previous admitted trading day. Only the
                # hot update is delayed; the long-memory prior stays unchanged.
                midnight=int(pd.Timestamp(r.date,tz='UTC').value)
                previous=midnight_by_day.get(r.day-1,midnight-86400*NS)
                cutoff=r.entry_ns-(midnight-previous)
                recent=base[(eday[base]>=r.day-cfg['recent_previous_days']-1)&(av[base]<=cutoff)]
            recent=recent[esess[recent]==r.session] if name!='previous_session' else recent
            if name=='hot2_flow' and r.flow!=-2:
                recent=recent[eflow[recent]==r.flow]
            hot=summarize(utility[recent],np.ones(len(recent)),eday[recent])
            alpha=hot['n']/(hot['n']+prior)
            mu=alpha*hot['mean']+(1-alpha)*estimate
            err=max(hot['se'],se*.5)
            can_update=supported and hot['n']>=cfg['hot_min_episodes']
            row[name]=multiplier(mu,err) if can_update else context_mult
            row[name+'_n']=hot['n'];row[name+'_mean_R']=mu
            row[name+'_updated']=can_update
        rows.append(row)
    return pd.concat([x,pd.DataFrame(rows)],axis=1)
