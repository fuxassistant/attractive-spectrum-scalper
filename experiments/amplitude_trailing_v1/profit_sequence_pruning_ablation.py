"""Pre-March matched counterfactual teacher ablation after prospective policies were sealed.

Both models have the same causal inputs, random seed, optimizer and valid action mask at
inference. The comparator also trains on unequal pairs involving unreachable, HARD-equivalent
actions. The existing model removes these duplicated preference judgments during training.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_pair_rank as P
from . import profit_sequence_feasibility as E
from .profit_sequence_data import DEST, SOURCE, ORDERS, KEY, save_json
from experiments.amplitude_oracle_v1.run import sha256

END=datetime.fromisoformat('2026-11-18T10:32:00+00:00')


def training(root,arch):
    import psutil
    proc=psutil.Process()
    allowed=proc.cpu_affinity()
    proc.cpu_affinity([allowed[-1 if arch=='summary' else -2]])
    output=root/'development_pruning_teacher'
    output.mkdir(exist_ok=True)
    final=root/'final_march_april_v1'/'freeze.json'
    if not final.is_file():
        raise ValueError('This post-selection diagnostic is permanently excluded from prospective choices')
    dates=[d for d in json.loads((SOURCE/'protocol.json').read_text())['dates'] if d<'2026-03-01']
    m,x=M.read_x(dates,root)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    can=E.masks(E.inputs(m))[0]
    old,valid_amount,a,b=P.pair_targets(raw[:,:,0],can)
    new,all_amount,aa,bb=P.pair_targets(raw[:,:,0],np.ones_like(can))
    eligible=can[:,a]&can[:,b]
    if not np.array_equal(aa,a) or not np.array_equal(bb,b) or not np.array_equal(new[eligible],old[eligible]):
        raise ValueError('Pruning changed the identity of common comparisons')
    identity=dict(arch=arch,dates=dates,code_sha=sha256(Path(__file__)),reference_code_sha=sha256(Path(P.__file__)),
        choices_already_sealed=sha256(final),planned_fits=18,resource='one CPU per architecture',
        all_unequal_pairs=int(np.count_nonzero(new[known])),removed_unequal_pairs=int(np.count_nonzero((new!=old)[known])),
        all_cash_weight=float(np.sum(all_amount[known],dtype=np.float64)),removed_cash_weight=float(np.sum((all_amount-valid_amount)[known],dtype=np.float64)))
    save_json(output/(arch+'_protocol.json'),identity)
    fits=0
    for seed in [171,719,1381]:
      for objective in ['pair_cash','pair_sign']:
        cfg=T.model_config(arch,seed=seed,objective=objective,epochs=24,patience=4)
        for fold in T.FOLDS:
            if datetime.now(timezone.utc)>=END:
                save_json(output/(arch+'_status.json'),dict(status='TIME_LIMIT_BETWEEN_FITS',complete_fits=fits))
                return
            reference=root/'pair_rank_cv'/(arch+'-'+M.signature(cfg))/fold/'scored.json'
            if not reference.exists():
                raise ValueError('Original paired comparison missing')
            P.evaluate(m,x,raw,y,known,can,new,all_amount,a,b,cfg,fold,output)
            fits+=1
    save_json(output/(arch+'_status.json'),dict(status='COMPLETE',complete_fits=fits))


def report(root):
    output=root/'development_pruning_teacher'
    rows=[]
    changes=[]
    for mark in sorted((output/'pair_rank_cv').glob('*/*/scored.json')):
        folder=mark.parent
        ref=root/'pair_rank_cv'/folder.parent.name/folder.name
        rec=json.loads(mark.read_text())
        cfg=rec['cfg']
        if json.loads((ref/'scored.json').read_text())['cfg']!=cfg:
            raise ValueError('Mismatched model configuration')
        a=pd.read_csv(ref/'model_daily.csv').set_index('date')
        b=pd.read_csv(folder/'model_daily.csv').set_index('date')
        if not a.index.equals(b.index):
            raise ValueError('Different session support')
        x=pd.read_parquet(ref/'oof_actions.parquet')
        z=pd.read_parquet(folder/'oof_actions.parquet')
        if not x[KEY+['gate_ns']].equals(z[KEY+['gate_ns']]):
            raise ValueError('Different gate identities')
        changing=x.arm.ne(z.arm).groupby(x.date).mean()
        d=a-b
        d['action_disagreement']=changing.reindex(d.index)
        d['arch'],d['objective'],d['seed'],d['fold']=cfg['arch'],cfg['objective'],cfg['seed'],rec['fold']
        rows.append(d.reset_index())
        changes.append(dict(arch=cfg['arch'],objective=cfg['objective'],seed=cfg['seed'],fold=rec['fold'],
            complete_days=len(d),gate_rows=len(x),changed=int((x.arm!=z.arm).sum()),pruned_gain=a.delta.mean(),
            unpruned_gain=b.delta.mean(),matched_increment=d.delta.mean()))
    data=pd.concat(rows,ignore_index=True)
    pd.DataFrame(changes).to_csv(output/'per_fit.csv',index=False)
    data.to_parquet(output/'paired_session_results.parquet',index=False)
    out=[]
    for (arch,obj),items in data.groupby(['arch','objective']):
        complete_seeds=items.groupby('seed').fold.nunique()
        full=complete_seeds[complete_seeds==len(T.FOLDS)].index
        if not len(full):continue
        days=items[items.seed.isin(full)].groupby('date').mean(numeric_only=True)
        d=days.delta.to_numpy()
        ix=np.random.default_rng(3159).integers(0,len(d),(6000,len(d)))
        bs=d[ix].mean(1)
        out.append(dict(arch=arch,objective=obj,sessions=len(d),seeds=len(full),mean_pruned_minus_unpruned=d.mean(),
            ci025=np.quantile(bs,.025),ci975=np.quantile(bs,.975),strict_change=days.strict.mean(),
            favorable_change=days.favorable.mean(),action_disagreement=days.action_disagreement.mean()))
    summary=pd.DataFrame(out)
    summary.to_csv(output/'training_pruning_effect.csv',index=False)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['train','report'])
    p.add_argument('--root',type=Path,default=DEST)
    p.add_argument('--arch',choices=['summary','cnn'])
    a=p.parse_args()
    if a.step=='train':training(a.root,a.arch)
    else:print(report(a.root).to_string(index=False))
