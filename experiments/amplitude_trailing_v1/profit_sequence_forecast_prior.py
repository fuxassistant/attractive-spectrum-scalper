"""Seal simple per-arm reference forecasts, then measure forecast skill on an already sealed choice.

The comparison changes only the forecast. Both sides predict the same selected arm in each
transaction. The refs are estimated on earlier fit sessions, independent of prospective Y.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_controls as C
from .profit_sequence_data import DEST, SOURCE, KEY, save_json


FEATURES = ['risk', 'target_left_r', 'live_age', 'live_adverse_r']
NAMES = M.REGRESSION + M.EVENTS


def metadata(root, dates):
    columns = KEY + ['gate_ns'] + FEATURES
    return pd.concat([pd.read_parquet(root/'tapes'/d/'meta.parquet', columns=columns)
                      for d in dates], ignore_index=True)


def band_ids(meta):
    # Raw side is already aligned in target distance, elapsed age and signed adverse excursion.
    if not np.isfinite(meta[FEATURES]).all(axis=None):
        raise ValueError('Missing geometry for a filled and still-live gate')
    scale = meta.scale_s.map({180: 0, 360: 1, 540: 2}).to_numpy()
    target = meta.target_frac.map({.50: 0, .85: 1}).to_numpy()
    if not np.isfinite(scale).all() or not np.isfinite(target).all():
        raise ValueError('Unexpected trade geometry')
    distance = np.searchsorted([.25,.75,1.5], meta.target_left_r, side='right')
    age = np.searchsorted([15.,60.], meta.live_age, side='right')
    risk = np.searchsorted([.75,1.50], meta.live_adverse_r, side='right')
    return ((((scale*2+target)*4+distance)*3+age)*3+risk).astype(int)


def prepare(root, dest, rehearsal):
    dates = json.loads((SOURCE/'protocol.json').read_text())['dates']
    cutoff = '2026-02-01' if rehearsal else '2026-03-01'
    earlier = [d for d in dates if d < cutoff]
    later = ([d for d in dates if cutoff <= d < '2026-03-01'][:3] if rehearsal else
             [d for d in dates if cutoff <= d < '2026-05-01'])
    fit_dates = earlier[:-12]
    dest.mkdir(parents=True, exist_ok=True)
    seal = dest/'forecast_seal.json'
    if seal.exists():
        result = json.loads(seal.read_text())
        if (result['fit_dates'] != fit_dates or result['eval_dates'] != later or
            result['predictions_sha'] != sha256(dest/'prior_forecasts.npz') or
            result['keys_sha'] != sha256(dest/'keys.parquet')):
            raise ValueError('Reference seal mismatch')
        return result
    train = metadata(root, fit_dates)
    ev = metadata(root, later)
    raw = M.read_raw(train)
    y, complete = M.targets(raw, train.risk.to_numpy())
    data = y[complete].astype(float)
    weight = T.session_weights(train.loc[complete,'date'].to_numpy()).astype(float)
    global_prior = np.average(data, weights=weight, axis=0)
    labels = band_ids(train)[complete]
    evlabels = band_ids(ev)
    pseudo_rows = 48.
    pred = np.broadcast_to(global_prior, (len(ev), *global_prior.shape)).copy()
    for group in np.unique(evlabels):
        ix = labels == group
        support = weight[ix].sum()
        if support:
            pred[evlabels == group] = ((data[ix]*weight[ix,None,None]).sum(axis=0) +
                                       global_prior*pseudo_rows)/(support+pseudo_rows)
    ev[KEY+['gate_ns']].to_parquet(dest/'keys.parquet', index=False)
    np.savez_compressed(dest/'prior_forecasts.npz', uniform=global_prior.astype('float32'),
                        geometry=pred.astype('float32'))
    result = dict(fit_dates=fit_dates, eval_dates=later, rows=len(ev), fit_complete=int(complete.sum()),
                  fixed_last_dates_for_early_stopping=len(earlier)-len(fit_dates), pseudo_rows=pseudo_rows,
                  fields=FEATURES, assigned_with='causal geometry bins on R-to-target, scale, target fraction, elapsed age and prior adverse excursion',
                  prior='same-trade-arm global constant from equal-weight fitting sessions',
                  keys_sha=sha256(dest/'keys.parquet'), predictions_sha=sha256(dest/'prior_forecasts.npz'),
                  source_sha=sha256(Path(__file__)), at_utc=pd.Timestamp.now(tz='UTC').isoformat())
    save_json(seal, result)
    return result


def score(root, dest, final):
    seal = json.loads((dest/'forecast_seal.json').read_text())
    locked = json.loads((final/'freeze.json').read_text())
    opened = json.loads((final/'outcome_open_started.json').read_text())
    if (seal['at_utc'] >= opened['at_utc'] and locked['screening']!='rehearsal'):
        raise ValueError('Reference forecasts must predate opening the outcomes')
    if (sha256(dest/'keys.parquet') != seal['keys_sha'] or
        sha256(dest/'prior_forecasts.npz') != seal['predictions_sha'] or
        sha256(final/'gated_decisions.parquet') != locked['decisions_sha'] or
        set(locked['fit_dates']) != set(seal['fit_dates'])):
        raise ValueError('Different fit dates or predictions from locked inputs')
    d = pd.read_parquet(final/'gated_decisions.parquet')
    x = metadata(root, seal['eval_dates'])
    keys = pd.read_parquet(dest/'keys.parquet')
    if not keys.equals(d[keys.columns]) or not keys.equals(x[keys.columns]):
        raise ValueError('Forecast identity mismatch')
    risk = pd.read_parquet(final/'gate_prior_risk.parquet')
    if not keys.equals(risk[keys.columns]):
        raise ValueError('Risk ceiling identity mismatch')
    raw = np.load(final/'paired_outcomes.npy')
    y, complete = M.targets(raw, x.risk.to_numpy())
    refs = np.load(dest/'prior_forecasts.npz')
    rows = []
    days = pd.factorize(x.loc[complete,'date'], sort=True)[0]
    count = np.bincount(days)
    rng = np.random.default_rng(653)
    picks = rng.integers(0,len(count),(4000,len(count)))
    idx = np.arange(len(d))
    for role, desc in locked['roles'].items():
        if 'models' not in desc:
            continue
        arm = d['arm_'+role].to_numpy()
        obs = y[idx,arm]
        for j, name in enumerate(NAMES):
            for ceiling in ([False,True] if name in ('strict','favorable') else [False]):
                learned = d['pred_'+role+'_'+name+('_budgeted' if ceiling else '')].to_numpy()
                loss = (learned-obs[:,j])**2
                for typ in ['uniform','geometry']:
                    central = refs[typ][arm,j] if typ=='uniform' else refs[typ][idx,arm,j]
                    if ceiling:
                        central = np.where(risk[name+'_still_possible'],central,0.)
                    ref_loss = (central-obs[:,j])**2
                    dense = np.bincount(days, weights=loss[complete])/count
                    ref = np.bincount(days, weights=ref_loss[complete])/count
                    diff = ref-dense
                    bs = diff[picks].mean(1)
                    blocks = C.moving_block_means(diff,np.random.default_rng(653))
                    rows.append(dict(role=role,target=name,reference=typ,enforce_pregate_ceiling=ceiling,
                         rows=int(complete.sum()),sessions=len(count),model_loss=dense.mean(),baseline_loss=ref.mean(),
                         mean_loss_saved=diff.mean(),ci025=np.quantile(bs,.025),ci975=np.quantile(bs,.975),
                         moving5_ci025=np.quantile(blocks,.025),moving5_ci975=np.quantile(blocks,.975)))
    pd.DataFrame(rows).to_csv(final/'forecast_skill_vs_priors.csv',index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['freeze','score'])
    p.add_argument('--root',type=Path,default=DEST)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--final',type=Path)
    p.add_argument('--rehearse',action='store_true')
    a = p.parse_args()
    if a.stage=='freeze':
        print(prepare(a.root,a.output,a.rehearse))
    else:
        score(a.root,a.output,a.final)
