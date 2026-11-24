"""Pre-March teacher describing the time, money and excursion frontier after the same live gate.

The elapsed-time cuts describe realized exits within the seven registered strategies.
They do not simulate a new policy that liquidates at the cut.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .profit_sequence_data import DEST, KEY, ORDERS, SOURCE, NS, save_json
from .profit_sequence_teacher_labels import bits


def nondominated(values, available):
    # A possible action j dominates i when j is weakly better in every coordinate
    # and strictly better in at least one. Coordinates here are money to maximize.
    n, arms, _ = values.shape
    dominated = np.zeros((n,arms),bool)
    for i in range(arms):
        rel = values-values[:,i:i+1,:]
        weak = np.all(rel >= 0,axis=2)
        improved = np.any(rel > 0,axis=2)
        dominated[:,i] = np.any(available & weak & improved,axis=1)
    return available & ~dominated


def describe(root=DEST):
    folder=root/'development_pareto_teacher'
    folder.mkdir(exist_ok=True)
    labels=pd.read_parquet(root/'development_teacher_targets'/'teacher_only.parquet')
    ceilings=pd.read_parquet(root/'development_risk_prefix'/'causal_grade_support.parquet',
        columns=KEY+['gate_ns','strict_still_possible','favorable_still_possible'])
    shifts=2**np.arange(len(ORDERS),dtype=np.int16)
    dates=json.loads((SOURCE/'protocol.json').read_text())['dates']
    info=[]
    menus=[]
    rows=[]
    for date in [k for k in dates if k < '2026-03-01']:
        prior=labels[labels.date.eq(date)].reset_index(drop=True)
        cols=KEY+['gate_ns','fill_offset','risk']+[key+'_'+arm for key in ('net','mae','dd','hold') for arm in ORDERS]
        source=pd.read_parquet(SOURCE/'days'/(date+'.parquet'),columns=cols)
        q=source[source.gate_ns.ge(0)].sort_values(KEY).reset_index(drop=True)
        if not q[KEY+['gate_ns']].equals(prior[KEY+['gate_ns']]):
            raise ValueError('Teacher keys differ')
        budget=ceilings[ceilings.date.eq(date)].reset_index(drop=True)
        if not q[KEY+['gate_ns']].equals(budget[KEY+['gate_ns']]):
            raise ValueError('Risk-budget keys differ')
        # These source fields use double precision. Index time exits in integer nanoseconds
        # and quote-derived cash/excursions in micro-USD for deterministic tie handling.
        raw={k:q[[k+'_'+a for a in ORDERS]].to_numpy() for k in ('net','mae','dd','hold')}
        complete=np.logical_and.reduce([np.isfinite(m).all(1) for m in raw.values()])
        if not np.array_equal(complete,prior.teacher_all_known):
            raise ValueError('Different source censoring')
        net,mae,dd,hold=[raw[x] for x in ('net','mae','dd','hold')]
        age=(q.gate_ns.to_numpy()-q.origin_ns.to_numpy()-q.fill_offset.to_numpy())[:,None]
        after=np.rint(np.nan_to_num(hold)*NS).astype('int64')-age
        if (after[complete]<0).any() or (hold[complete]>540+1e-6).any():
            raise ValueError('Exit outside permitted clock')
        feasible=(prior.structurally_possible_mask.to_numpy()[:,None]&shifts)!=0
        arm_known=np.logical_and.reduce([np.isfinite(m) for m in raw.values()])
        can=complete[:,None]&feasible
        values=np.stack([np.rint(np.nan_to_num(net)*1e6),-np.rint(np.nan_to_num(mae)*1e6),
                         -np.rint(np.nan_to_num(dd)*1e6),-after],axis=2).astype('int64')
        front=nondominated(values,can)
        if np.any(complete&~front.any(1)):
            raise ValueError('A complete finite choice set needs at least one maximal element')
        # Count distinct real endpoints among incomparable strategies as a trader would.
        same=(after[:,:,None]==after[:,None,:])&front[:,None,:]
        repeat=np.tril(same,k=-1).any(2)
        count=(front&~repeat).sum(1)
        record=q[KEY+['gate_ns']].copy()
        record['all_known']=complete
        record['teacher_frontier_mask']=bits(front)
        record['teacher_distinct_frontier_exits']=np.where(complete,count,-1)
        record['teacher_hard_dominated']=pd.array(np.where(complete,~front[:,0],None),dtype='boolean')
        risk=q.risk.to_numpy()[:,None]
        strict=(net>=.5*risk-1e-7)&(mae<=.75*risk+1e-7)&(dd<=risk+1e-7)
        favorable=(net>1e-7)&(mae<=1.5*risk+1e-7)&(dd<=2*risk+1e-7)
        near=prior.teacher_near_010r_feasible_mask.to_numpy()
        for grade, flags in [('any',np.ones_like(can)),('strict',strict),('favorable',favorable)]:
            for secs in [30,90,180,540]:
                available=can&flags&(after<=secs*NS)
                kept=bits(available)
                attainable=available.any(1)
                best=np.where(attainable,np.max(np.where(available,net,-np.inf),axis=1),np.nan)
                worst=np.where(attainable,np.min(np.where(available,net,np.inf),axis=1),np.nan)
                mask=bits(available&(net>=best[:,None]-1e-7))
                # A grade/duration constraint is monotone in all four Pareto coordinates.
                # Every feasible maximum therefore has an equally good frontier representative.
                if ((bits(front)&mask==0)&attainable).any():
                    raise ValueError('Filtered oracle maximum is missing from frontier')
                budget_left=(budget[grade+'_still_possible'].to_numpy() if grade!='any' else
                             np.ones(len(q),bool))
                known_qualifying=feasible&arm_known&flags&(after<=secs*NS)
                if (known_qualifying.any(1)&~budget_left).any():
                    raise ValueError('Observed exit violates prior risk bound')
                possible_unknown=(feasible&~arm_known).any(1)&budget_left
                proven_yes=known_qualifying.any(1)
                unresolved=~proven_yes&possible_unknown
                record[f'teacher_{grade}_{secs}s_mask']=kept
                # A partially observed menu can still settle this binary reachability target.
                record[f'teacher_{grade}_{secs}s_any']=pd.array(np.where(unresolved,None,proven_yes),dtype='boolean')
                median=np.median(after[(available&front)])/NS if (available&front).any() else np.nan
                menus.append(dict(date=date,grade=grade,remaining_seconds=secs,total_gates=len(q),complete=complete.sum(),
                    censored=(~complete).sum(),any_strategy=attainable.sum(),num_feasible=available.sum(),
                    all_support_proven_yes=proven_yes.sum(),all_support_proven_no=(~proven_yes&~unresolved).sum(),
                    all_support_unresolved=unresolved.sum(),partial_proven_yes=(proven_yes&~complete).sum(),
                    near_unconstrained_optimum=((kept&near)!=0).sum(),hard_also_feasible=available[:,0].sum(),
                    mean_best_known=float(np.nanmean(best)) if attainable.any() else np.nan,
                    mean_worst_known=float(np.nanmean(worst)) if attainable.any() else np.nan,
                    best_delta_to_hard=float(np.nansum(best-net[:,0])),median_seconds_on_feasible_frontier=median))
        rows.append(record)
        for cnt in range(1,len(ORDERS)+1):
            info.append(dict(date=date,distinct_frontier_exits=cnt,gates=int((complete&(count==cnt)).sum())))
    result=pd.concat(rows,ignore_index=True)
    result.to_parquet(folder/'teacher_time_risk_menus.parquet',index=False)
    table=pd.DataFrame(menus)
    table.to_csv(folder/'daily_duration_quality.csv',index=False)
    table['weighted_best']=table.mean_best_known.fillna(0)*table.any_strategy
    table['weighted_worst']=table.mean_worst_known.fillna(0)*table.any_strategy
    total=table.groupby(['grade','remaining_seconds']).agg(sessions=('date','nunique'),gates=('total_gates','sum'),
        known=('complete','sum'),censored=('censored','sum'),feasible_gates=('any_strategy','sum'),
        admissible_strategies=('num_feasible','sum'),hard_feasible=('hard_also_feasible','sum'),near_best=('near_unconstrained_optimum','sum'),
        cash_best=('weighted_best','sum'),cash_worst=('weighted_worst','sum'),sum_best_delta_to_unfiltered_hard=('best_delta_to_hard','sum'))
    for col,num in [('mean_best_if_feasible','cash_best'),('mean_worst_if_feasible','cash_worst')]:
        total[col]=total[num]/total.feasible_gates
    total['feasible_share_complete']=total.feasible_gates/total.known
    total.to_csv(folder/'duration_quality.csv')
    bounds=table.groupby(['grade','remaining_seconds'])[['total_gates','all_support_proven_yes','all_support_proven_no','all_support_unresolved','partial_proven_yes']].sum()
    if (bounds.total_gates!=bounds[['all_support_proven_yes','all_support_proven_no','all_support_unresolved']].sum(axis=1)).any():
        raise ValueError('Partial support partition failed')
    bounds['minimum_feasible_share']=bounds.all_support_proven_yes/bounds.total_gates
    bounds['maximum_feasible_share']=(bounds.all_support_proven_yes+bounds.all_support_unresolved)/bounds.total_gates
    bounds.to_csv(folder/'partial_duration_quality.csv')
    counts=pd.DataFrame(info).groupby('distinct_frontier_exits').gates.sum()
    counts.to_csv(folder/'frontier_complexity.csv')
    save_json(folder/'receipt.json',dict(status='COMPLETE',maximum_date=max(result.date),rows=len(result),known=int(result.all_known.sum()),
        non_unique_frontier=int((result.teacher_distinct_frontier_exits>1).sum()),hard_dominated=int(result.teacher_hard_dominated.sum()),
        order=ORDERS,tolerance='Integer microdollars on quote-derived money/MAE/drawdown; exit times at native nanoseconds.',
        method='Ex-post menu over seven registered policies following first +0.25R. Cash, smaller realized MAE, smaller maximum drawdown, and faster exit jointly define dominance. Causal reachability removes inert copies of hard. Two policies ending at the same time count as one outcome.',
        cutoff='Remaining seconds measure exit time after the gate for existing rules. A new mandatory timeout would require its own venue-price execution replay.',
        partial='Any censored arm masks the exact oracle set. Three-valued per-gate existence can be proven YES by any known admissible exit, NO by known misses/no structurally possible unknown with the available pre-gate risk, or remains NULL. Future teacher fields never enter forecasts.'))
    return folder


if __name__=='__main__':
    print(describe())
