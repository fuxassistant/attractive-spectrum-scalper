"""Examples selected from immutable X and identity, before looking at Y."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT
from experiments.loser_walkforward_v2.prepare import dump
from .place import extract_place_features, LEDGER_FIELDS
from .prepare import previous_weekday

NS=1_000_000_000


def select_scenes(f):
    x=f.loc[f.split.eq('test')&~f.excluded_main].drop_duplicates('origin_id').copy()
    x['hash']=x.origin_id.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
    selected=[]
    for phase in ('DRIVE','COUNTER'):
        selected.extend(x.loc[x.phase.eq(phase)].sort_values('hash').head(2).origin_id.tolist())
    for date in ('2026-07-22','2026-08-03','2026-08-24','2026-08-31'):
        cutoff=int(pd.Timestamp(date+'T13:00:00Z').value)
        g=x.loc[x.date.eq(date)&x.t_ns.ge(cutoff)].sort_values('t_ns')
        if len(g):selected.append(g.origin_id.iloc[0])
    selected=list(dict.fromkeys(selected))
    selected+=x.loc[~x.origin_id.isin(selected)].sort_values('hash').head(10-len(selected)).origin_id.tolist()
    return selected


def sampled(q,start,end,origin,value,critical=(),maximum=1000):
    t=q.available_ns.to_numpy(np.int64); left=np.searchsorted(t,start,'left');right=np.searchsorted(t,end,'right')
    if right<=left:return []
    ix=set(np.linspace(left,right-1,min(maximum,right-left),dtype=int).tolist())
    prices=value[left:right]
    ix.update([left+int(np.argmin(prices)),left+int(np.argmax(prices))])
    for at in critical:
        j=int(np.searchsorted(t,int(at),'left'))
        ix.update(k for k in (j-1,j,j+1) if left<=k<right)
    good=q.valid.to_numpy(bool)&(q.bid_nano.to_numpy()>0)&(q.ask_nano.to_numpy()>q.bid_nano.to_numpy())&(q.epoch.to_numpy()>=0)
    broken=np.flatnonzero((np.diff(t[left:right])>30*NS)|(np.diff(q.epoch.to_numpy()[left:right])!=0)) +left+1
    ix.update(broken.tolist());ix.update((broken-1).tolist())
    bad=set(broken.tolist())
    return [dict(seconds=float((int(t[j])-origin)/NS),price=float(value[j]) if good[j] and j not in bad else None) for j in sorted(ix)]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--study',required=True);args=ap.parse_args()
    out=ROOT/args.study; protocol=json.loads((out/'protocol.json').read_text()); source=Path(protocol['input'])
    f=pd.read_parquet(out/'observations.parquet');pred=np.load(out/'predictions.npz')
    variants=protocol['config']['variants'];selected=select_scenes(f);scenes=[]
    issued=pd.read_parquet(out/'policy_trace.parquet')
    issued=issued.loc[issued.variant.eq('sequence')&issued.control.eq('model')&issued.split.eq('test')&issued.selected].sort_values('t_ns')
    decision_examples=[];next_clock=-1
    for row in issued.itertuples():
        if int(row.t_ns)>=next_clock and row.origin_id not in selected:
            decision_examples.append(row.origin_id);next_clock=int(row.t_ns)+3600*NS
            if len(decision_examples)==2:break
    selected+=decision_examples
    for oid in selected:
        rows=f.loc[f.origin_id.eq(oid)];r=rows.iloc[0];origin=int(r.t_ns)
        receipt=json.loads((source/'days'/r.date/'receipt.json').read_text())
        q=pd.read_parquet(Path(receipt['source'])/'quotes.parquet',columns=['available_ns','bid_nano','ask_nano','valid','epoch'])
        qt=q.available_ns.to_numpy(np.int64);bid=q.bid_nano.to_numpy(np.int64)/NS
        mid=(q.bid_nano.to_numpy(np.int64)+q.ask_nano.to_numpy(np.int64))/(2*NS)
        j=int(np.searchsorted(qt,origin,'right')-1);origin_bid=float(bid[j])
        prior=[];previous=previous_weekday(r.date)
        while len(prior)<4 and (source/'days'/previous/'place_state.pkl').exists():
            if previous in protocol['config']['excluded_dates']:break
            with (source/'days'/previous/'place_state.pkl').open('rb') as stream:state=pickle.load(stream)
            if state.contract!=r.symbol:break
            prior.insert(0,(previous,state));previous=previous_weekday(previous)
        center=int(np.floor(r.extreme_price));radius=max(8,min(30,int(np.ceil(4*r.risk_per_oz))))
        queries=[]
        for price in range(center-radius,center+radius+1):
            a=r.to_dict();a['t_ns']=origin;a['origin_id']=f'{oid}:profile:{price}';a['extreme_price']=float(price)+.5
            a['extreme2']=2*price*NS+NS
            queries.append(a)
        profile,current_state,_=extract_place_features(q,pd.DataFrame(queries),current_date=r.date,contract=r.symbol,history_days=prior)
        points=[]
        if profile.place_bin_nano.nunique()!=len(profile):
            raise AssertionError('Profile queries must address distinct absolute price bands')
        for _,row in profile.iterrows():
            points.append(dict(price=float(row.place_bin_nano/NS+.5),seconds=float(row.x_place_profile_week_mid_dwell_s),
                visits=float(row.x_place_order_week_completed),last_age_s=float(row.x_place_profile_week_age_s)))
        ledger=[];band=int(r.place_bin_nano)
        for day,state in [*prior,(r.date,current_state)]:
            for entry in state.ledger[state.ledger[:,0]==band]:
                entry=dict(zip(LEDGER_FIELDS,map(int,entry)))
                if entry['complete_ns']>origin:continue
                ledger.append(dict(date=day,entry_seconds=(entry['entry_ns']-origin)/NS,
                    exit_seconds=(entry['complete_ns']-origin)/NS,incoming=entry['incoming'],outgoing=entry['outgoing'],
                    dwell_s=entry['dwell_ns']/NS,duration_s=entry['duration_ns']/NS))
        critical=[];actions=[]
        for index,a in rows.iterrows():
            critical.append(int(a.clean_exit_ns))
            for c in f.columns:
                if c.startswith('first_') and c.endswith('_seconds') and pd.notna(a[c]):
                    critical.append(origin+int(round(float(a[c])*NS)))
            actions.append(dict(action_id=a.action_id,physical_side=int(a.physical_side),take_multiple=int(a.take_R),
                actual_clean=float(a.clean_reward_R),actual_econ=float(a.economic_reward_R),
                clean_event=a.clean_action_event,full_horizon_known=bool(a.full_horizon_known),economic_status=a.economic_status,
                clean_exit_s=(int(a.clean_exit_ns)-origin)/NS,economic_exit_s=(int(a.economic_exit_ns)-origin)/NS,
                terminal_R=float(a.terminal_R),mfe_R=float(a.mfe_R),mae_R=float(a.mae_R),
                time_underwater_fraction=float(a.time_underwater_fraction),
                predictions={v:dict(pred_clean=float(pred[v+'__q_clean'][index]),pred_econ=float(pred[v+'__q_economic'][index]),
                    path_prob=pred[v+'__path'][index].tolist(),retention_prob=pred[v+'__retention'][index].tolist()) for v in variants}))
        future=sampled(q,origin,origin+300*NS,origin,bid,critical)
        future.insert(0,dict(seconds=0.,price=origin_bid))
        last=int(np.searchsorted(qt,origin+300*NS,'right')-1)
        future.append(dict(seconds=300.,price=float(bid[last]) if bool(r.full_horizon_known) else None))
        scenes.append(dict(origin_id=oid,date=r.date,t_ns=str(origin),phase=r.phase,side=int(r.side),
            origin_price=float(r.origin_price),origin_bid=origin_bid,anchor_price=float(r.anchor_price),extreme_price=float(r.extreme_price),
            risk_per_oz=float(r.risk_per_oz),area_low=band/NS,area_high=band/NS+1,
            price_past=sampled(q,origin-45*60*NS,origin,origin,mid),
            price_future=sampled(q,origin,origin+300*NS,origin,mid,critical),bid_future=future,
            price_profile=points,profile_scope='Supported midpoint dwell: current prefix plus up to four previous admitted weekdays of same contract.',
            visit_ledger=ledger[-20:],memory={c:float(r[c]) for c in f if c.startswith('x_place_')},actions=actions,
            selection=('First two issued primary OPEN decisions at least one hour apart; chosen by past forecast and policy clock, never reward.'
                if oid in decision_examples else 'Two minimum identity hashes per phase; first after13UTC on four predetermined dates; hash fill to10. Future not inspected.'),
            line_note='Quote line is decimated; extrema and first-band/action-exit timestamps retained. Outcomes use full native tape.'))
        print(json.dumps(dict(scene=oid,profile_levels=len(points),visits=len(ledger))),flush=True)
    dump(out/'scenes.json',dict(variants=variants,scenes=scenes))


if __name__=='__main__':main()
