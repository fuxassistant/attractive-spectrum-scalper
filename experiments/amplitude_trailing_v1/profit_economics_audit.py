"""Certify the sealed six-account economics and the scope of the frequency-matched control."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .verify import Checks, NS, _sha


ARMS = ['hard','breakeven','tight','medium','wide','lock_quarter','delayed']
ROLES = ['hard','fixed','best_development','selected']
KEYS = ['date','origin_ns','side','scale_s','target_frac']


def shuffled_moments(actions, pnl):
    """Mean and variance when each group permutes its action multiset uniformly."""
    n = len(actions)
    if n == 0:
        return 0.,0.
    cross = pnl[:,actions] - pnl[:,0,None]
    mean = cross.mean(axis=1).sum()
    if n == 1:
        return float(mean),0.
    residual = cross - cross.mean(axis=1,keepdims=True) - cross.mean(axis=0,keepdims=True) + cross.mean()
    return float(mean),float(np.square(residual).sum()/(n-1))


def late_exclusions(search):
    snap=search/'cutoff_snapshot_v1'
    completed=json.loads((search/'finalization_receipt.json').read_text())
    m=json.loads((snap/'manifest.json').read_text())
    if (completed['snapshot_sha256']!=_sha(snap/'manifest.json') or
        completed['ranking_sha256']!=_sha(search/'development_ranking.csv') or
        completed['freeze_sha256']!=_sha(search/'freeze.json')):
        raise ValueError('Original selection changed')
    for name,h in m['trials'].items():
        if _sha(search/name)!=h or _sha(snap/name)!=h:raise ValueError('A signed candidate changed: '+name)
    utc=lambda stamp:datetime.fromtimestamp(stamp,timezone.utc)
    deadline=datetime.fromisoformat(m['deadline_utc'])
    late={}
    for file in sorted(search.glob('trial_[0-9][0-9][0-9].csv')):
        if file.name not in m['trials']:
            published=utc(file.stat().st_mtime)
            if published<=deadline:raise ValueError('Trial published before cutoff omitted')
            late[file.name]=dict(last_write_utc=published.isoformat(),sha256=_sha(file))
    result=dict(observed_utc=datetime.now(timezone.utc).isoformat(),frozen_trials=len(m['trials']),
                frozen_candidate_margins=completed['candidate_margins'],after_cutoff=len(late),excluded=late,
                original_ranking=completed['ranking_sha256'],retrospective_reranking_performed=False)
    dest=search/'postcutoff_trial_inventory.json'
    if dest.exists():raise FileExistsError(dest)
    dest.write_text(json.dumps(result,indent=2))
    return result


def labels(day, study):
    pf = pq.ParquetFile(study/'days'/(day+'.parquet'))
    if not pf.metadata.num_rows:
        return pd.DataFrame(columns=KEYS)
    metrics = [m+'_'+a for a in ARMS for m in ('net','mae','dd')]
    columns = KEYS+['gate_ns','relative_position','status','fill_offset','risk']+metrics
    df = pf.read(columns=[k for k in columns if k in pf.schema_arrow.names]).to_pandas()
    for k in set(columns)-set(df):
        if df.gate_ns.ge(0).any():
            raise ValueError('Incomplete gated treatment panel '+k)
        df[k] = np.nan
    dist = df.relative_position.to_numpy()
    long = df.side.eq(1)
    selected = ((dist<.5)|((dist==.5)&long))&df.scale_s.eq(360)&df.target_frac.eq(.85)
    return df[selected].copy()


def audit(study, final, economics, out):
    # Evaluation labels may be read only after both decision and outcome seals exist.
    sealed=json.loads((final/'seal.json').read_text());scored=json.loads((final/'score_receipt.json').read_text())
    prepared=json.loads((final/'prepared.json').read_text()); report=json.loads((economics/'receipt.json').read_text())
    if (sealed['choice_sha']!=_sha(final/'evaluation_decisions.parquet') or scored['seal_sha']!=_sha(final/'seal.json')
        or report['evaluation']!=_sha(final/'score_receipt.json') or sealed['sealed_utc']>scored['scored_utc']):
        raise ValueError('Invalid choice, scoring or economics seal')
    dates=prepared['evaluation_dates']
    if min(dates)<'2026-03-01' or max(dates)>='2026-05-01':
        raise ValueError('Unexpected evaluation date')
    choices=pd.read_parquet(final/'evaluation_decisions.parquet')
    accounts=pd.read_csv(final/'account_days_by_phase.csv').set_index(['date','phase','role'])
    reference=pd.read_csv(economics/'primary.csv').set_index('role')
    sims=pd.read_csv(economics/'same_frequency_controls.csv').sort_values('iteration')
    check=Checks();groups=[];daily=[];complete=0
    rows_by_role={r:Counter() for r in ROLES}
    for day in dates:
        raw=labels(day,study)
        if len(raw) and raw.duplicated('origin_ns').any():
            raise ValueError('Multiple simultaneous orders on one cash account')
        start=pd.Timestamp(day+' 08:15',tz='UTC').value; clocks=np.arange(361)*120*NS+start
        if len(raw):
            check('actual_schedule',np.isin(raw.origin_ns,clocks))
            # A complete seven-action shelf is only required by the random-control diagnostic.
            source=raw[raw.gate_ns>=0]
            current=choices[choices.date.eq(day)&choices.organizer]
            keys=KEYS+['gate_ns']
            joined=source.merge(current[keys+ROLES+['phase']],on=keys,how='inner',validate='one_to_one')
            check('exact_gated_keys', len(source)==len(current)==len(joined))
            block=joined.iloc[np.flatnonzero(np.isfinite(joined[['net_'+a for a in ARMS]]).all(axis=1))].copy()
            group_keys=[block.side,block.phase,((block.origin_ns//(3600*NS))%24)//3]
            for (side,phase,hour), group in block.groupby(group_keys):
                y=group[['net_'+a for a in ARMS]].to_numpy()
                z=group.selected.to_numpy(dtype=int); n=len(z)
                exp,var=shuffled_moments(z,y)
                count = np.bincount(z,minlength=len(ARMS))
                groups.append((day,int(side),int(phase),int(hour),n,int(np.sum(count>0)),
                               int((z!=0).sum()),float((y[np.arange(n),z]-y[:,0]).sum()),exp,var,
                               (n - np.square(count).sum()/n)))
                complete+=n
            by_time=raw.set_index('origin_ns')
            acts=current.set_index('origin_ns')
            check('account_entry_choice_time',np.array_equal(acts.phase,((acts.index.to_numpy()-start)//(120*NS))%6))
        else:
            by_time=pd.DataFrame();acts=pd.DataFrame()
        for phase in range(6):
            phase_clocks=clocks[phase::6]
            for role in ROLES:
                summary=Counter()
                for clock in phase_clocks:
                    summary['slots']+=1
                    if clock not in by_time.index:
                        summary['idle_ineligible']+=1
                        continue
                    q=by_time.loc[clock];gate=int(q.gate_ns)>=0
                    summary['eligible']+=1;summary['gates']+=int(gate)
                    arm=ARMS[int(acts.loc[clock,role])] if gate else 'hard'
                    if q.status in (0,3):
                        if gate:raise ValueError('Reached gate without fill')
                        summary['known_unfilled']+=1
                        continue
                    known=np.isfinite(q['net_'+arm]);hard_known=np.isfinite(q.net_hard)
                    if not known:
                        summary['unknown']+=1;summary['unknown_after_entry']+=int(q.fill_offset>=0)
                        continue
                    pay=q['net_'+arm];mae=q['mae_'+arm];dd=q['dd_'+arm];risk=q.risk
                    if not np.isfinite([mae,dd,risk]).all():raise ValueError('Incomplete path for known trade')
                    summary['known_fills']+=1
                    summary['positive_fills']+=int(pay>1e-8);summary['net']+=pay
                    summary['strict']+=int(pay>=.5*risk-1e-8 and mae<=.75*risk+1e-8 and dd<=risk+1e-8)
                    summary['favorable']+=int(pay>1e-8 and mae<=1.5*risk+1e-8 and dd<=2*risk+1e-8)
                    if hard_known:summary['paired_delta']+=pay-q.net_hard
                fields=['slots','gates','unknown','net','paired_delta']
                ref=accounts.loc[(day,phase,role)]
                check('independent_slot_economics',np.isclose([summary[k] for k in fields],
                      [ref.slots,ref.reached,ref.unknown,ref.known_pnl,ref.paired_delta],atol=1e-7,rtol=0),[day,phase,role])
                check('denominator_accounting',summary['slots']==summary['idle_ineligible']+summary['known_unfilled']+
                      summary['unknown']+summary['known_fills'])
                rows_by_role[role].update(summary)
                daily.append(dict(date=day,phase=phase,role=role,**summary))
    frame=pd.DataFrame(daily).fillna(0)
    report_roles=[]
    for role,total in rows_by_role.items():
        ref=reference.loc[role]
        check('economics_primary',np.isclose([total['net']/6,total['paired_delta']/6,total['unknown'],total['gates'],total['slots']],
              [ref.account_equivalent_pnl,ref.paired_gain,ref.unknown,ref.gates,ref.slots],rtol=0,atol=1e-7),role)
        support=total['known_fills'];over=total['slots']-total['unknown']
        report_roles.append(dict(role=role,**total,strict_per_completed=total['strict']/support if support else None,
            favorable_per_completed=total['favorable']/support if support else None,strict_per_known_slot=total['strict']/over if over else None,
            favorable_per_known_slot=total['favorable']/over if over else None,account_equivalent_known_net=total['net']/6))
    dist=pd.DataFrame(groups,columns=['date','side','phase','utc_3h','size','unique_actions','nonhard',
                    'observed','null_mean','null_variance','expected_different_actions'])
    variable=dist[dist.unique_actions>=2]
    exact_mean=dist.null_mean.sum()/6; exact_sd=np.sqrt(dist.null_variance.sum())/6
    observed=dist.observed.sum()/6
    check('matched_control_observed',np.isclose(observed,sims.mean_account_delta.iloc[0],atol=1e-7))
    check('common_support',complete==report['common_complete_gates'])
    rngsum=sims.mean_account_delta.iloc[1:]
    permutation=dict(complete_gates=int(complete),all_strata=len(dist),nonconstant_action_strata=len(variable),
                gates_in_nonconstant_strata=int(variable['size'].sum()),observed_nonhard_actions=int(dist.nonhard.sum()),
                nonhard_actions_in_nonconstant_strata=int(variable.nonhard.sum()),
                expected_positions_assigned_a_different_action=float(dist.expected_different_actions.sum()),
                observed_common_paired_gain=observed,exact_permutation_mean=exact_mean,exact_permutation_sd=exact_sd,
                simulated_mean=float(rngsum.mean()),simulated_sd=float(rngsum.std()),samples=len(rngsum),
                one_sided_tail_with_observed=(1+int((rngsum>=observed-1e-8).sum()))/(len(rngsum)+1))
    result=dict(**check.record(),dates=len(dates),roles=report_roles,matched_control=permutation,
         decision_sha256=sealed['choice_sha'],economics_sha256=_sha(economics/'receipt.json'))
    out.mkdir(parents=True,exist_ok=False)
    frame.to_csv(out/'audit_account_day_grades.csv',index=False);dist.to_csv(out/'audit_control_support.csv',index=False)
    (out/'econ_independent.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['study','final','economics','out']:p.add_argument(n,type=Path)
    a=p.parse_args();r=audit(a.study,a.final,a.economics,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
