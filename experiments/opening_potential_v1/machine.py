"""Load a fitted opening evaluator and issue reviewable action cards from X.

This inference interface never reads target files, realized rewards, or future
quotes. Its caller must supply the same causally prepared feature snapshot.
The original experiment's recent-feedback adapters remain separate audited
replays; this interface exposes only the frozen fitted variants.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from experiments.mechanical_lab.data import digest
from experiments.loser_walkforward_v2.prepare import dump
from .targets import frozen_risk_nano

ACTIONS=('continuation_1r','continuation_2r','counter_1r','counter_2r')


def transform_snapshot(frame,definition):
    columns=definition['columns']
    if any(not c.startswith('x_') or 'future' in c.lower() for c in columns):
        raise ValueError('Only causal X columns are admitted')
    a=frame[columns].to_numpy(float); missing=~np.isfinite(a)
    v=np.where(missing,np.asarray(definition['median']),a)
    return np.c_[np.clip((v-np.asarray(definition['mean']))/np.asarray(definition['std']),-8,8),missing.astype(float)]


class OpeningPotentialMachine:
    def __init__(self,study,variant='sequence'):
        self.study=Path(study)
        manifest=json.loads((self.study/'manifest.json').read_text())
        if digest(self.study/'models.json')!=manifest['artifacts']['models.json']:
            raise ValueError('Fitted model identity changed')
        models=json.loads((self.study/'models.json').read_text())
        if variant not in models:
            raise ValueError('Runtime interface supports frozen geometry/profile/sequence/mbo variants')
        self.models=models[variant];self.variant=variant
        self.protocol=json.loads((self.study/'protocol.json').read_text())
        self.threshold=self.protocol['config']['policy']['minimum_predicted_economic_R']

    def assess(self,snapshots):
        frame=snapshots.copy()
        if frame.origin_id.duplicated().any():raise ValueError('One feature snapshot per origin required')
        if frame.t_ns.dtype.kind not in 'iu':raise TypeError('Integer publication clock required')
        if not frame.side.isin([-1,1]).all():raise ValueError('Known past-leg direction required')
        predictions={}
        for action,model in self.models.items():
            x=transform_snapshot(frame,model['transform']);a=np.c_[x,np.ones(len(x))]
            predictions[action]=dict(q_clean=a@np.asarray(model['mean_clean']),
                q_economic=a@np.asarray(model['mean_economic']),
                path=softmax(a@np.asarray(model['path_theta']),axis=1),
                retention=softmax(a@np.asarray(model['retention_theta']),axis=1))
        cards=[]
        for j,r in enumerate(frame.itertuples(index=False)):
            actions=[]
            risk=frozen_risk_nano(r.amplitude)/1e9
            for action in ACTIONS:
                p=predictions[action];ret=p['retention'][j];hit=1-ret[0]
                actions.append(dict(action_id=action,physical_side=int(r.side)*(1 if action.startswith('continuation') else -1),
                    take_R=1 if action.endswith('1r') else 2,stop_R=1,deadline_ns=str(int(r.t_ns)+300*10**9),
                    expected_clean_R=float(p['q_clean'][j]),expected_economic_R=float(p['q_economic'][j]),
                    first_event_time_probabilities=p['path'][j].tolist(),
                    gain_return_retention_probabilities=ret.tolist(),p_gain1=float(hit),
                    p_return_given_gain1=float((ret[3]+ret[4])/hit) if hit>0 else None,
                    p_terminal_half_R_given_gain1=float((ret[2]+ret[4])/hit) if hit>0 else None))
            best=max(actions,key=lambda a:a['expected_economic_R'])
            supported=getattr(r,'x_place_profile_current_quote_known',0.)==1.
            chosen=best['action_id'] if supported and best['expected_economic_R']>self.threshold else 'WAIT'
            cards.append(dict(origin_id=r.origin_id,issued_ns=str(int(r.t_ns)),variant=self.variant,
                risk_per_oz=risk,horizon_seconds=300,actions=actions,selected_action=chosen,
                current_quote_supported=bool(supported),
                selection_rule='max predicted economic mean > 0.05R, otherwise WAIT',
                status='EXPLORATORY_RESEARCH_NOT_ADMITTED_FOR_TRADING',
                probability_scope='Each head coherent internally; cross-action/head implications audited separately.'))
        return cards


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--study',required=True);ap.add_argument('--features',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--variant',default='sequence');args=ap.parse_args()
    frame=pd.read_parquet(args.features)
    cards=OpeningPotentialMachine(args.study,args.variant).assess(frame)
    dump(Path(args.out),dict(cards=cards))


if __name__=='__main__':main()
