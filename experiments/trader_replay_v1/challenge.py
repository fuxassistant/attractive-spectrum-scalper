"""Append one explicitly synthetic continuity challenge to prepared replay data.

The source is scene_04, whose continuation_1r closes before 40 seconds. Only one
future publication's validity bit changes. Past X and model forecasts stay exact;
the native target builder recomputes all four outcomes. This is a contract test,
never an additional historical observation or a model-performance sample.
"""
from __future__ import annotations

import argparse
import copy
import json
import uuid
from pathlib import Path

import pandas as pd

from experiments.opening_potential_v1.targets import NS, evaluate_origin, quote_arrays
from .game import encoded, safe, sha


CHALLENGE_ID = 'challenge_gap'
PARENT_ID = 'scene_04'
TITLE = 'КОНТРОЛЬ: разрыв записи после 40 с (синтетика)'
NOTE = ('Синтетический контроль: в копии scene_04 одна публикация после 40 с '
        'помечена невалидной. Прошлое и прогноз сохранены. Ранняя закрытая сделка '
        'известна, полный пяти минутный таргет UNKNOWN. Это не новая рыночная выборка.')


def _atomic_json(path, value):
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(encoded(value), encoding='utf-8', newline='\n')
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def append_challenge(data):
    data = Path(data).resolve()
    catalog_path, manifest_path = data / 'catalog.json', data / 'manifest.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    existing = [s for s in manifest['scenes'] if s['id'] == CHALLENGE_ID]
    listed = [s for s in catalog['scenes'] if s['id'] == CHALLENGE_ID]
    if existing or listed:
        if len(existing) != 1 or len(listed) != 1 or not existing[0].get('synthetic'):
            raise ValueError('Challenge catalog/manifest disagreement; no existing files changed')
        for ext, field in (('json', 'packet_sha256'), ('parquet', 'quotes_sha256')):
            if sha(data / f'{CHALLENGE_ID}.{ext}') != existing[0][field]:
                raise ValueError('Existing synthetic challenge hash changed')
        return dict(status='already_prepared', receipt=existing[0])

    parent = next(s for s in manifest['scenes'] if s['id'] == PARENT_ID)
    parent_catalog = next(s for s in catalog['scenes'] if s['id'] == PARENT_ID)
    parent_packet_path, parent_quotes_path = data / f'{PARENT_ID}.json', data / f'{PARENT_ID}.parquet'
    if sha(parent_packet_path) != parent['packet_sha256'] or sha(parent_quotes_path) != parent['quotes_sha256']:
        raise ValueError('Parent scene differs from its recorded hashes')
    original = json.loads(parent_packet_path.read_text(encoding='utf-8'))
    packet = copy.deepcopy(original)
    quotes = pd.read_parquet(parent_quotes_path)
    origin = int(packet['past']['t_ns'])
    candidates = quotes.index[quotes.available_ns >= origin + 40 * NS]
    if len(candidates) == 0:
        raise ValueError('Parent does not contain the requested future publication')
    index = int(candidates[0])
    if not bool(quotes.loc[index, 'valid']):
        raise ValueError('Selected parent publication was already invalid')
    mutation_ns = int(quotes.loc[index, 'available_ns'])
    if mutation_ns <= origin:
        raise AssertionError('Only future data may be changed')
    quotes.loc[index, 'valid'] = False

    coverage = int(quotes.available_ns.max()) + 1
    native = evaluate_origin(quote_arrays(quotes),
                             dict(t_ns=origin, side=int(packet['past']['side']),
                                  amplitude=float(packet['past']['amplitude']),
                                  origin_id=packet['past']['origin_id']), coverage)
    by_action = {r['action_id']: r for r in native}
    for target in packet['targets']:
        actual = by_action[target['action_id']]
        if actual['full_horizon_known']:
            raise AssertionError('Injected invalidity must censor every full-horizon teacher')
        target.update(safe(actual))
        target['retention_state_index'] = -1
    early = by_action['continuation_1r']
    parent_early = next(t for t in original['targets'] if t['action_id'] == 'continuation_1r')
    if (early['clean_action_event'] != 'TAKE' or early['clean_exit_ns'] >= mutation_ns
            or early['clean_exit_ns'] != parent_early['clean_exit_ns']
            or early['clean_reward_R'] != parent_early['clean_reward_R']):
        raise AssertionError('The diagnostic must preserve the earlier known TAKE1')
    if packet['features'] != original['features'] or packet['predictions'] != original['predictions'] or packet['past'] != original['past']:
        raise AssertionError('Challenge changed pre-decision information')
    packet.update(synthetic=True, synthetic_note=NOTE, parent_scene_id=PARENT_ID,
                  selection='Synthetic contract diagnostic from scene_04; excluded from historical model evaluation.')

    quotes_path, packet_path = data / f'{CHALLENGE_ID}.parquet', data / f'{CHALLENGE_ID}.json'
    temporary_quotes = quotes_path.with_name(quotes_path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        quotes.to_parquet(temporary_quotes, index=False)
        temporary_quotes.replace(quotes_path)
    finally:
        if temporary_quotes.exists():
            temporary_quotes.unlink()
    _atomic_json(packet_path, packet)
    receipt = dict(id=CHALLENGE_ID, synthetic=True, control_kind='invalid_quote_after_40s',
                   parent_scene_id=PARENT_ID, origin_id=packet['past']['origin_id'],
                   parent_quotes_sha256=parent['quotes_sha256'], parent_packet_sha256=parent['packet_sha256'],
                   source=str(parent_quotes_path), source_sha256=parent['quotes_sha256'],
                   quote_rows=len(quotes), native_target_equivalence=True,
                   evaluation_coverage_end_ns=str(coverage),
                   mutation=dict(row_index=index, available_ns=str(mutation_ns),
                                 seconds_from_origin=(mutation_ns - origin) / NS,
                                 field='valid', before=True, after=False),
                   unchanged_past_features_and_forecasts=True,
                   excluded_from_market_performance=True,
                   quotes_sha256=sha(quotes_path), packet_sha256=sha(packet_path))
    manifest['scenes'].append(receipt)
    catalog['scenes'].append(dict(id=CHALLENGE_ID, date=parent_catalog['date'], title=TITLE,
                                  phase=parent_catalog['phase'], side=parent_catalog['side'],
                                  synthetic=True, control_kind=receipt['control_kind'], parent_scene_id=PARENT_ID))
    catalog['protocol']['synthetic_controls'] = 'One constructed continuity test, excluded from historical evaluation.'
    # Publish the manifest before the catalog: no visible ID can refer to missing data.
    # Each file replacement is atomic; all prior scene files and receipts remain intact.
    _atomic_json(manifest_path, manifest)
    _atomic_json(catalog_path, catalog)
    return dict(status='prepared', receipt=receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    args = parser.parse_args()
    print(encoded(append_challenge(args.data)), flush=True)
