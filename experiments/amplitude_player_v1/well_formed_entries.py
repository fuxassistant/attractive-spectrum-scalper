"""Seal an additional signal-close geometry comparator without accessing trade outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256,write_json
from . import learner,runner


SPEC=Path(__file__).with_name('well_formed_entries_protocol.json')
SOURCES={'project':('events_test_v1','test_run_v1'),'november':('events_late_v1','late_run_v1')}


def guard(root):
    proof=root/'well_formed_v1'/'before_y.json';r=runner.read(proof)
    if r['model_freeze']!=runner.guard(root) or r['spec_sha256']!=sha256(SPEC):raise ValueError('Additional pre-Y rule or original model changed')
    return sha256(proof)


def select(origins,events,values):
    keys=['event_id','episode_id','decision_minute'];x=events.merge(values[keys+['enter_active','v_managed_cash']],on=keys,validate='1:1')
    if len(x)!=len(events) or len(x)!=len(values):raise ValueError('Candidate/score roster differs')
    # Only a new armed wall contact can become an order. Dwell and recovery remain in the original frozen player's book.
    contacts=x[x.kind_code.eq(0)&x.risk_to_stop.gt(0)&x.room_after_cost.gt(0)]
    if len(contacts):
        mark=contacts.signal_close.to_numpy();side=contacts.side.to_numpy();stop=contacts.stop_price.to_numpy();centre=contacts.target_price.to_numpy()
        if not np.allclose(side*(mark-stop),contacts.risk_to_stop,atol=1e-8,rtol=0) or not np.allclose(side*(centre-mark)-.50,contacts.room_after_cost,atol=1e-8,rtol=0):
            raise ValueError('The contact admissibility must be the known signal-close mark')
    m=contacts.sort_values(['decision_minute','event_id']);a=contacts[contacts.enter_active].sort_values(['decision_minute','v_managed_cash','event_id'],ascending=[True,False,True]);orders=origins[['episode_id']].copy()
    for label,frame in [('mechanical',m),('active',a)]:
        by=frame.drop_duplicates('episode_id').set_index('episode_id').event_id;orders[label]=orders.episode_id.map(by).fillna(-1).astype('int64')
    return orders,dict(candidates=len(x),armed_contacts=int(x.kind_code.eq(0).sum()),eligible_contacts=len(contacts),eligible_active_contacts=len(a))


def entries(root):
    proof=guard(root);out=root/'well_formed_v1';seals={}
    if (out/'entry_seal.json').exists():raise FileExistsError(out/'entry_seal.json')
    for label,(year_root,run_root) in SOURCES.items():
        year=root/year_root/'2026';run=root/run_root;ac=runner.read(run/'entry_seal.json');value=run/'entry_values.parquet'
        if ac['source_events']!=sha256(year/'events.parquet') or ac['origins']!=sha256(year/'episodes.parquet') or ac['values']!=sha256(value):raise ValueError('Changed original X-stage receipt')
        x=pd.read_parquet(year/'events.parquet',columns=['event_id','episode_id','decision_minute','kind_code','side','signal_close','risk_to_stop','room_after_cost','stop_price','target_price'])
        orders,stats=select(pd.read_parquet(year/'episodes.parquet',columns=['episode_id']),x,pd.read_parquet(value,columns=['event_id','episode_id','decision_minute','v_managed_cash','enter_active']))
        src=out/label;src.mkdir(exist_ok=True);path=src/'entry_ids.parquet';orders.to_parquet(path,index=False)
        seals[label]=dict(orders=sha256(path),original_entry_seal=sha256(run/'entry_seal.json'),slot_count=len(orders),stats=stats,
             sent_mechanical=int(orders.mechanical.ge(0).sum()),sent_active=int(orders.active.ge(0).sum()))
    write_json(out/'entry_seal.json',dict(status='BOTH_DATASETS_ENTRY_IDS_SEALED_ONLY_X',time_utc=runner.stamp(),rules=proof,code=sha256(Path(__file__)),sources=seals))


def protection(root):
    proof=guard(root);out=root/'well_formed_v1';entry=runner.read(out/'entry_seal.json');seals={}
    if entry['rules']!=proof or entry['code']!=sha256(Path(__file__)):raise ValueError('Changed entry program')
    if (out/'action_seal.json').exists():raise FileExistsError(out/'action_seal.json')
    bundle=learner.load_model(root/'learner_dev_v1'/'model.joblib')
    for label,(year_root,run_root) in SOURCES.items():
        year=root/year_root/'2026';run=root/run_root;src=out/label;orders_file=src/'entry_ids.parquet';main=runner.read(run/'action_seal.json')
        if sha256(orders_file)!=entry['sources'][label]['orders'] or main['entry_seal']!=entry['sources'][label]['original_entry_seal']:raise ValueError('Changed entry roster')
        if sha256(run/'gate_x.parquet')!=main['gate_x'] or sha256(run/'stop_values.parquet')!=main['stops']:raise ValueError('Changed causally available post-fill inputs')
        orders=pd.read_parquet(orders_file);sent=np.unique(orders[['mechanical','active']].to_numpy());sent=sent[sent>=0]
        gates=pd.read_parquet(run/'gate_x.parquet');gates=gates[gates.event_id.isin(sent)].reset_index(drop=True)
        stops=learner.predict_stop(bundle,gates)[['event_id','gate_status','gate_minute','stop_action']]
        stored=pd.read_parquet(run/'stop_values.parquet',columns=list(stops));stored=stored[stored.event_id.isin(sent)].reset_index(drop=True)
        if not stops.equals(stored):raise ValueError('Frozen stop prediction differs on a selected contact')
        info=pd.read_parquet(year/'events.parquet',columns=['event_id','side','decision_minute']);rows=[]
        for role in ('mechanical','active'):
            raw=orders[['episode_id',role]].rename(columns={role:'event_id'}).merge(info,on='event_id',how='left',validate='m:1').merge(stops,on='event_id',how='left',validate='m:1')
            if raw.loc[raw.event_id.ge(0),'stop_action'].isna().any():raise ValueError('A selected order lacks the stop decision')
            for control in ('hard','managed'):
                plan=raw.copy();plan['arm']=0 if control=='hard' else plan.stop_action.fillna(0).astype(int);plan['role']='wf_'+role+'_'+control
                if (plan.arm.gt(0)&~plan.gate_status.eq(1)).any():raise ValueError('Trailing before visible gate')
                rows.append(plan.drop(columns='stop_action'))
        actions=pd.concat(rows,ignore_index=True);path=src/'actions.parquet';actions.to_parquet(path,index=False)
        seals[label]=dict(actions=sha256(path),original_gate_seal=sha256(run/'action_seal.json'),unique_orders=len(sent),slot_roles=len(actions))
    write_json(out/'action_seal.json',dict(status='BOTH_DATASETS_STOP_ACTIONS_SEALED_BEFORE_SCORE',time_utc=runner.stamp(),rules=proof,entry=sha256(out/'entry_seal.json'),code=sha256(Path(__file__)),sources=seals))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['entries','protection']);p.add_argument('root',type=Path);a=p.parse_args()
    if a.stage=='entries':entries(a.root)
    else:protection(a.root)
