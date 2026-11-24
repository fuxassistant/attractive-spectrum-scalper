"""Shape-specific pre-March OOF checks against exact frequency-preserving control expectations.

Compare resolved decisions to permutations inside the same date, 2h, side, scale, target
and shape band. The exact expected payoff at a gate is its own vector of seven realized
counterfactuals averaged with the observed action frequencies in its exchange cell.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import profit_sequence_model as M
from . import profit_sequence_select as S
from . import profit_sequence_strata as G
from . import profit_sequence_train as T
from .profit_sequence_data import DEST, KEY, ORDERS, save_json
from experiments.amplitude_oracle_v1.run import sha256


def oof(root,selection,role):
    spec=selection['selected_configs'].get(role)
    if spec is None:
        return None
    records=S.catalog(root)
    pieces=[]
    for fold in T.FOLDS:
        votes=[]
        pieces_meta=None
        for cfg in spec['configs']:
            rec=next(r for r in records if r['cfg']==cfg and r['kind']==spec['kind'] and r['fold']==fold)
            f=pd.read_parquet(rec['path']/'blocked_decisions.parquet',columns=KEY+['gate_ns','arm_'+spec['rule']])
            keys=f[KEY+['gate_ns']].copy()
            if pieces_meta is not None and not keys.equals(pieces_meta):
                raise ValueError('OOF sibling misalignment')
            pieces_meta=keys
            votes.append(f['arm_'+spec['rule']].to_numpy())
        pieces_meta['arm']=S.majority(votes)
        pieces.append(pieces_meta)
    return pd.concat(pieces,ignore_index=True)


def expected(meta,arms,returns,band):
    groups=meta[KEY].copy()
    groups['hour2']=(meta.origin_ns//10**9%86400)//7200
    groups['band']=band
    g=groups.groupby(['date','hour2','side','scale_s','target_frac','band'],dropna=False,sort=False).ngroup().to_numpy()
    counts=np.bincount(g*len(ORDERS)+arms,minlength=(g.max()+1)*len(ORDERS)).reshape(-1,len(ORDERS))
    p=counts/counts.sum(axis=1,keepdims=True)
    return np.einsum('ni,ni->n',p[g],returns),((counts[g]>0).sum(axis=1)>1)


def analyze(root,selection,output,sealed=None):
    output.mkdir(parents=True,exist_ok=True)
    evidence={}
    if sealed is None:
        lock=json.loads((selection/'model_selection.json').read_text())
        actions_by_role={r:oof(root,lock,r) for r in ['adaptive','binary']}
        dates=sorted(actions_by_role['adaptive'].date.unique())
        if not dates or max(dates)>='2026-03-01':
            raise ValueError('Only development OOF dates are admitted')
        evidence['split']='December-February chronological OOF'
    else:
        freeze=json.loads((sealed/'freeze.json').read_text())
        opened=json.loads((sealed/'labels_opened.json').read_text())
        if (sha256(sealed/'paired_outcomes.npy')!=opened['outcome_sha'] or
            sha256(sealed/'gated_decisions.parquet')!=freeze['decisions_sha'] or
            sha256(sealed/'freeze.json')!=opened['freeze_sha'] or
            freeze['model_selection_sha']!=sha256(selection/'model_selection.json')):
            raise ValueError('Final outcomes, choices, or selection do not match their seals')
        dates=freeze['evaluation_dates']
        d=pd.read_parquet(sealed/'gated_decisions.parquet',columns=KEY+['gate_ns','arm_adaptive','arm_binary'])
        actions_by_role={r:d[KEY+['gate_ns','arm_'+r]].rename(columns={'arm_'+r:'arm'}) for r in ['adaptive','binary']}
        evidence.update(split=freeze['screening'],decisions_sha=freeze['decisions_sha'],target_sha=opened['outcome_sha'])
    meta=pd.concat([pd.read_parquet(root/'tapes'/d/'meta.parquet',columns=KEY+['gate_ns']+G.EXTRA)
                    for d in dates],ignore_index=True)
    raw=(np.load(sealed/'paired_outcomes.npy') if sealed is not None else M.read_raw(meta))
    truth,complete=M.targets(raw,meta.risk.to_numpy())
    delta=raw[:,:,0]-raw[:,[0],0]
    budgets=G.state_bands(meta)
    daily=[]
    details=[]
    for role,actions in actions_by_role.items():
        if not meta[KEY+['gate_ns']].equals(actions[KEY+['gate_ns']]):
            raise ValueError('Different OOF and source gate identities')
        a=actions.arm.to_numpy()
        ix=np.arange(len(meta))
        true=delta[ix,a]
        for feature in ['iterations','range_width_change','side_signed_center_shift']:
            band=budgets[feature].astype(str).to_numpy()
            null,movable=expected(meta,a,delta,band)
            q=pd.DataFrame(dict(date=meta.date,band=band,known=complete,movable=movable,changed=a!=0,
                raw=true,null=null,excess=true-null,strict=truth[ix,a,4]-truth[:,0,4],favorable=truth[ix,a,5]-truth[:,0,5],
                hold=raw[ix,a,3]-raw[:,0,3]))
            for value,g in q.groupby('band'):
                v=g[g.known].copy()
                if v.empty:
                    continue
                name=role+'|'+feature+'|'+value
                by=v.groupby('date').agg(excess=('excess','mean'),raw=('raw','mean'),null=('null','mean'),
                    changed=('changed','mean'),strict=('strict','mean'),favorable=('favorable','mean'),hold=('hold','mean'))
                by['comparison']=name
                daily.append(by.reset_index())
                details.append(dict(comparison=name,role=role,axis=feature,band=value,all_gates=len(g),known=len(v),
                    dates=len(by),movable_known=int(v.movable.sum()),**{k:float(by[k].mean()) for k in ['raw','null','excess','changed','strict','favorable','hold']}))
    df=pd.DataFrame(details).set_index('comparison')
    store=pd.concat(daily,ignore_index=True)
    store.to_csv(output/'paired_session_states.csv',index=False)
    panel=store.pivot(index='date',columns='comparison',values='excess').reindex(columns=df.index).to_numpy()
    rng=np.random.default_rng(10761)
    picks=rng.integers(0,len(panel),size=(6000,len(panel)))
    drawn=panel[picks]
    observed=np.isfinite(drawn).sum(axis=1)
    bs=np.divide(np.nansum(drawn,axis=1),observed,
                 out=np.full(observed.shape,np.nan),where=observed>0)
    center=df.excess.to_numpy()
    se=np.nanstd(bs,axis=0,ddof=1)
    stable=(se>1e-9)&(df.dates>=10).to_numpy()
    crit=(np.nanquantile(np.nanmax(np.abs((bs[:,stable]-center[stable])/se[stable]),axis=1),.95)
          if stable.any() else np.nan)
    df['pointwise_ci025']=np.nanquantile(bs,.025,axis=0)
    df['pointwise_ci975']=np.nanquantile(bs,.975,axis=0)
    df['simultaneous_low']=np.where(stable,center-crit*se,np.nan)
    df['simultaneous_high']=np.where(stable,center+crit*se,np.nan)
    df.to_csv(output/'shape_conditioned_timing.csv')
    contrasts=[]
    for role in ['adaptive','binary']:
        z=store[store.comparison.str.startswith(role+'|range_width_change|')].copy()
        z['band']=z.comparison.str.split('|',regex=False).str[-1]
        wide=z.pivot(index='date',columns='band',values='excess')
        for opponent in ['stable','expanded']:
            if not {'contracted',opponent}.issubset(wide):continue
            difference=(wide.contracted-wide[opponent]).dropna()
            if len(difference)<2:continue
            values=difference.to_numpy()
            boot=values[rng.integers(0,len(values),(6000,len(values)))].mean(1)
            contrasts.append(dict(role=role,comparison='contracted_minus_'+opponent,days=len(values),
                matched_difference=values.mean(),ci025=np.quantile(boot,.025),ci975=np.quantile(boot,.975)))
    pd.DataFrame(contrasts).to_csv(output/'contracted_vs_other.csv',index=False)
    save_json(output/'receipt.json',dict(completed=True,source_selection_sha=sha256(selection/'model_selection.json'),
        sessions=dates,gates=len(meta),all_pair_complete=int(complete.sum()),comparison_count=len(df),
        simultaneous_family=int(stable.sum()),bootstrap_draws=6000,simultaneous_critical=float(crit),
        scope='Action counts preserved exactly within each date/2h/side/scale/target/shape cell. Frequency-controlled mean is computed analytically from that same gate counterfactual menu. Date-resampled max standardized deviations across both roles, all three axes and observed bands. Contraction contrasts are secondary pointwise paired interval estimates. Subgroup timing does not qualify a tradable rule.',**evidence))
    return df


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEST)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sealed',type=Path)
    a=p.parse_args()
    print(analyze(a.root,a.selection,a.output,a.sealed)[['dates','known','excess','simultaneous_low','simultaneous_high']].round(4))
