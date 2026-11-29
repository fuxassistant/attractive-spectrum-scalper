"""Independently check full held-out gate feasibility and a CPU replay of signed actions without Y."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import profit_sequence_replay as replay
from .profit_sequence_mask_audit import reachable
from .profit_sequence_data import KEY
from .verify import Checks, NS, _sha


def run(seq, final, result):
    f=json.loads((final/'freeze.json').read_text());c=Checks()
    for path,key in [('gated_decisions.parquet','decisions_sha'),('gate_geometry.parquet','geometry_sha'),
                     ('gate_prior_risk.parquet','prior_risk_sha'),('data_inventory.json','data_inventory_sha')]:
        if _sha(final/path)!=f[key]:raise ValueError('Invalid '+key)
    for m in f['models']:
        dr=final/'models'/m['candidate']
        c('checkpoint_hashes',[_sha(dr/'model.pt')==m['model_sha'],_sha(dr/'fit.json')==m['fit_sha'],_sha(dr/m['scaler'])==m['scaler_sha']])
    c('training_chronology',max(f['training_dates'])<min(f['evaluation_dates']) and max(f['evaluation_dates'])<'2026-05-01')
    dec=pd.read_parquet(final/'gated_decisions.parquet')
    geom=pd.read_parquet(final/'gate_geometry.parquet')
    masks=pd.read_parquet(final/'gate_prior_risk.parquet')
    k=KEY+['gate_ns']
    geom=dec[k].merge(geom,on=k,validate='one_to_one')
    risk=dec[k].merge(masks,on=k,validate='one_to_one')
    cfg=json.loads((seq.parent/'profit_state_v1'/'protocol.json').read_text())['config']
    tar=np.rint(10*geom.side*(geom.target_px-geom.entry_price)).astype(int);stop=np.rint(10*geom.side*(geom.stop_px-geom.entry_price)).astype(int)
    r80=np.rint(geom.risk*80).astype(int);fill=geom.origin_ns+geom.fill_offset;possible=np.ones((len(dec),7),bool)
    for j,(name,activation,width,floor,age) in enumerate(cfg['treatments'][1:],start=1):
        ok=np.maximum(geom.gate_ns,fill+round(age*NS))+100_000_000<fill+540*NS
        physical=np.array([reachable(t,s,r,round(100*activation),round(100*width),None if floor is None else round(100*floor))
                             for t,s,r in zip(tar,stop,r80)])
        possible[:,j]=physical&ok
    arm=dec.arm_expert.to_numpy()
    c('selected_expert_physically_possible',possible[np.arange(len(dec)),arm])
    for role,model in f['roles'].items():
        if 'constant' in model:continue
        for grade in ['strict','favorable']:
            raw=dec['pred_'+role+'_'+grade].to_numpy();pr=dec['pred_'+role+'_'+grade+'_budgeted'].to_numpy()
            c('capped_forecast_preserves_viable',np.isclose(np.where(risk[grade+'_still_possible'].to_numpy(),raw,0),pr,rtol=0,atol=1e-8))
    rng=np.random.default_rng(40738)
    selected=set()
    for _,ids in dec.groupby('date',sort=False).indices.items():
        selected.update(rng.choice(ids,min(24,len(ids)),replace=False).tolist())
    changed=dec.arm_expert.ne(dec.arm_expert_base)
    selected.update(dec.index[changed][:256])
    ix=rng.permutation(sorted(selected))
    read,units=replay.M.read_x(f['evaluation_dates'],seq)
    if not read[k].equals(dec[k]):raise ValueError('Gate order changed')
    sub=read.iloc[ix].reset_index(drop=True);yy=dec.iloc[ix].reset_index(drop=True)
    for col in ['net_hard','net_tight','hold_tight','mae_tight','dd_hard','future_utility','reason_hard','fill_offset','entry_price']:
        sub[col]=rng.normal(0,1000,len(sub))
    torch.set_num_threads(1)
    re=replay.read_only_predict(sub,units[ix],final,f,'cpu',geometry=geom.sample(frac=1,random_state=7))
    c('cpu_stable_keys',re[k].equals(yy[k]))
    maximum=0.
    for role in f['roles']:
        c('cpu_actions_'+role,re['arm_'+role].to_numpy()==yy['arm_'+role].to_numpy())
    for col in yy:
        if col.startswith('pred_'):
            err=np.abs(yy[col].to_numpy()-re[col].to_numpy());maximum=max(maximum,float(err.max()))
            c('cpu_diagnostic_tolerance',err<3e-5,col)
    r=dict(**c.record(),dates=len(f['evaluation_dates']),signed_gate_rows=len(dec),models=len(f['models']),cpu_poison_rows=len(ix),
           max_cpu_vs_signed_abs_error=maximum,signed_arms_changed_by_mask=int(changed.sum()),held_out_outcome_files_read=0,
           freeze_sha=_sha(final/'freeze.json'),decisions_sha=f['decisions_sha'])
    result.mkdir(exist_ok=True,parents=True);(result/'frozen_x_only_independent.json').write_text(json.dumps(r,indent=2))
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['sequence','final','out']:p.add_argument(n,type=Path)
    a=p.parse_args();r=run(a.sequence,a.final,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
