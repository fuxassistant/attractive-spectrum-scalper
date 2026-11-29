"""One position, fixed size, delayed settlement; no equity-based selection."""
from __future__ import annotations
import hashlib
from collections import Counter
import numpy as np

NS=1_000_000_000


def chosen_side(row, direction='policy', seed=0):
    if direction=='policy':return int(row['side'])
    if direction=='reverse':return -int(row['side'])
    if direction=='long':return 1
    if direction=='short':return -1
    if direction=='coin':
        return 1 if hashlib.sha256(f'{seed}:{row["origin_id"]}'.encode()).digest()[0]&1 else -1
    raise ValueError('Unknown direction')


def describe(records, quantity_oz=100):
    complete=[r for r in records if r['status']=='COMPLETE']
    unknown=[r for r in records if r['status']=='CENSORED']
    values=np.array([r['net_per_oz'] for r in complete],float)
    equity=np.r_[0,np.cumsum(values)]
    losses=-values[values<0].sum();wins=values[values>0].sum()
    return dict(orders=len(records),complete=len(complete),empty=sum(r['status']=='EMPTY' for r in records),
        censored=len(unknown),fully_observed=not unknown,
        realized_net_per_oz=float(values.sum()),total_net_per_oz=None if unknown else float(values.sum()),
        total_net_usd=None if unknown else float(values.sum()*quantity_oz),
        mean_net_per_oz=float(values.mean()) if len(values) else None,
        win_fraction=float((values>0).mean()) if len(values) else None,
        wins=int((values>0).sum()),losses=int((values<0).sum()),flat=int((values==0).sum()),
        profit_factor=float(wins/losses) if losses else None,
        realized_max_drawdown_per_oz=float(np.max(np.maximum.accumulate(equity)-equity)),
        exposure_seconds=sum(float(r['holding_seconds']) for r in complete),
        note='Fixed quantity; drawdown here is realized settlement drawdown, not intratrade equity or margin.')


def replay(decisions, outcomes, *, direction='policy', seed=0, cooldown_seconds=30, quantity_oz=100):
    """Use an outcome only when its settlement becomes available.

    `outcomes[(origin_id, side)]` is an exogenous replay consequence. Until the
    pending order settles the account remains busy. Censoring halts the account;
    it never removes the order or replaces its unknown result with zero.
    """
    pending=None;ready_ns=-1;halted=False;records=[];gates=[]
    ordered=sorted(decisions,key=lambda r:(int(r['decision_ns']),int(r.get('decision_ordinal',-1)),r['origin_id']))
    for row in ordered:
        if row['status']!='SIGNAL':continue
        now=int(row['decision_ns'])
        clock=(now,int(row.get('decision_ordinal',-1)))
        if pending is not None:
            if pending['status']=='CENSORED':
                detected=pending.get('censor_ns')
                order=pending.get('censor_source_ordinal')
                if detected is not None and (int(detected),-1 if order is None else int(order))<=clock:halted=True
            elif pending['settled_ns'] is not None and (int(pending['settled_ns']),
                int(pending.get('exit_source_ordinal') or -1))<=clock:
                ready_ns=int(pending['settled_ns'])+int(cooldown_seconds*NS)
                pending=None
        gate='HALTED_UNKNOWN' if halted else 'BUSY' if pending is not None else 'COOLDOWN' if now<ready_ns else 'ACCEPTED'
        known_entry=pending is not None and pending.get('entry_ns') is not None and int(pending['entry_ns'])<=now
        gates.append(dict(origin_id=row['origin_id'],decision_ns=now,status=gate,
            active_origin_id=None if pending is None else pending['origin_id'],
            active_side=None if pending is None else pending.get('side'),
            active_entry_ns=pending.get('entry_ns') if known_entry else None,
            active_entry_price=pending.get('entry_price') if known_entry else None,
            cooldown_until_ns=ready_ns if gate=='COOLDOWN' else None))
        if gate!='ACCEPTED':continue
        side=chosen_side(row,direction,seed);outcome=outcomes[(row['origin_id'],side)]
        pending={**outcome,'origin_id':row['origin_id'],'date':row.get('date'),
                 'tactic':row.get('tactic'),'policy_side':int(row['side'])}
        records.append(pending)
    summary=describe(records,quantity_oz)
    summary.update(direction=direction,seed=seed,offered=len(gates),gate_counts=dict(Counter(g['status'] for g in gates)),
                   halted=halted or any(r['status']=='CENSORED' for r in records))
    return dict(summary=summary,records=records,gates=gates)
