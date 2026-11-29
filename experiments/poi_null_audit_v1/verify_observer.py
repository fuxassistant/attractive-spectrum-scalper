"""HTTP prefix audit of the served native/null scenes; UI review stays separate."""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from .race import LABELS
from .study import read
from experiments.poi_interaction_v1.prepare import dump, digest


def run(root, url):
    root = Path(root)
    data = root / 'study_v2'

    def get(path):
        with urlopen(url.rstrip('/') + path, timeout=20) as response:
            assert response.headers['Cache-Control'] == 'no-store'
            return json.load(response)

    catalog = get('/api/catalog')
    assert catalog == read(data / 'catalog.json')
    checks = []
    for scene in catalog['scenes']:
        packet = read(data / 'scenes' / (scene['id'] + '.json'))
        row = packet['row']
        t0 = int(row['t_ns'])
        event_delta = int(row['y20_event_ns']) - t0
        cursors = sorted(set([0, 1, 10, 30, 60, 119.999, 120] +
            [max(0, min(120, (event_delta + offset) / 1e9)) for offset in [-1, 1]]))
        blind = None
        for cursor in cursors:
            state = get('/api/state?' + urlencode(dict(scene=scene['id'], seconds=cursor)))
            if cursor == 0:
                blind = state
                assert state['event'] is None and state['horizon'] is None
            assert state['own'] == blind['own'] and state['donor'] == blind['donor']
            assert state['probabilities'] == blind['probabilities']
            assert all(point[0] <= cursor + 1e-9 for point in state['chart'])
            assert not any(key.startswith('y20') for key in state)
            if cursor < event_delta / 1e9:
                assert state['event'] is None
            if cursor > event_delta / 1e9:
                assert state['event']['label'] == LABELS[int(row['y20_label'])]
            if cursor < 120:
                assert state['horizon'] is None
            else:
                assert state['horizon']['known'] == row['y20_horizon_known']
                assert state['horizon']['delta'] == row['y20_close_delta']
                assert state['event']['label'] == LABELS[int(row['y20_label'])]
            checks.append(dict(scene=scene['id'], seconds=cursor,
                event=state['event'], horizon=state['horizon']))
    errors = {}
    for path in ['/study_v2/real.parquet', '/scenes/scene_01.json',
                 '/api/state?scene=scene_01&seconds=nan',
                 '/api/state?scene=scene_01&seconds=121', '/api/state?scene=missing']:
        try:
            get(path)
            raise AssertionError('Unexpected successful private/invalid request: ' + path)
        except HTTPError as error:
            expected = 400 if path.startswith('/api/') else 404
            assert error.code == expected
            errors[path] = error.code
    summary = get('/api/summary')
    assert summary['study'] == read(data / 'summary.json')
    assert summary['audit'] == read(root / 'source_audit_v1/receipt.json')
    assert summary['sensitivity'] == read(root / 'sensitivity_v1/summary.json')
    result = dict(status='VERIFIED_HTTP_PREFIX', scenes=len(catalog['scenes']),
        prefix_states=len(checks), checks=checks, rejected=errors,
        served_catalog_sha256=digest(data / 'catalog.json'),
        bounds='HTTP behavior and exact endpoint state; desktop/mobile visuals reviewed separately.')
    dump(root / 'visual_review/http_receipt.json', result)
    print(json.dumps(dict(status=result['status'], scenes=result['scenes'], prefix_states=len(checks))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8777')
    args = parser.parse_args()
    run(args.root, args.url)
