"""Bundle compact, hash-linked evidence after computation and visual review."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from experiments.poi_interaction_v1.prepare import dump, digest
from .study import HERE, read


def run(root):
    root = Path(root)
    repo = HERE.parents[1]
    study = read(root / 'study_v2/summary.json')
    manifest = read(root / 'study_v2/manifest.json')
    protocol = read(root / 'study_v2/protocol.json')
    audit = read(root / 'source_audit_v1/receipt.json')
    verification = read(root / 'verification/receipt.json')
    sensitivity = read(root / 'sensitivity_v1/summary.json')
    http = read(root / 'visual_review/http_receipt.json')
    manual = read(root / 'visual_review/manual_receipt.json')
    assert audit['status'] == 'BBO_RAW_RECONCILIATION_PASS'
    assert verification['status'] == 'VERIFIED_BOUNDED_NULL_PILOT'
    assert sensitivity['status'] == 'BOUNDED_CONTACT_SENSITIVITY_MEASURED'
    assert http['status'] == 'VERIFIED_HTTP_PREFIX'
    assert not manual['consoleWarningsAndErrors']
    assert digest(HERE / 'config.json') == manifest['config_sha256'] == protocol['sha256']
    for name, sha in protocol['code_sha256'].items():
        assert digest(HERE / name) == sha, ('Protocol source drift', name)
    for name, sha in verification['code_sha256'].items():
        assert digest(repo / name) == sha, ('Verified source drift', name)
    for relative, sha in manifest['artifacts'].items():
        assert digest(root / 'study_v2' / relative) == sha
    suite = ET.parse(root / 'tests.xml').getroot()[0]
    assert all(suite.attrib[k] == '0' for k in ['errors', 'failures', 'skipped'])
    dependencies = [
        'spectrum/market/acceptance.py', 'spectrum/market/calendar.py',
        'spectrum/market/source.py', 'experiments/poi_interaction_v1/prepare.py',
        'experiments/poi_interaction_v1/game.py',
        'experiments/zone_episode_lab/episodes.py', 'experiments/zone_episode_lab/candidates.py',
    ]
    sources = [p for p in HERE.rglob('*') if p.suffix in {'.py', '.json', '.html', '.css', '.js', '.md'} and p.name != 'evidence.json']
    sources += list((repo / 'spectrum/diagnostics').glob('*.py'))
    sources += [repo / name for name in dependencies]
    sources += [repo / 'tests' / name for name in [
        'test_market_nulls.py', 'test_poi_null_audit.py',
        'test_poi_null_observer.py', 'test_poi_null_sensitivity.py']]
    sources += [repo / 'docs/research/poi_null_review_20261109.md']
    artifacts = []
    for folder in ['source_audit_v1', 'sensitivity_v1', 'visual_review', 'verification']:
        artifacts += [p for p in (root / folder).rglob('*') if p.is_file()]
    artifacts += [root / 'study_v2' / name for name in ['summary.json', 'manifest.json', 'protocol.json']]
    artifacts += [root / 'tests.xml', root / 'tests.log']
    trades = read(root / 'source_audit_v1/trades.json')
    by_scale = {}
    for scale in ['10', '20', '40']:
        def reached(item):
            stats = item['stats'][scale]
            return sum(stats['labels'].get(k, 0) for k in ['UP_FIRST', 'DOWN_FIRST']) / stats['contacts']
        null = sorted(reached(item) for item in study['results'][1:])
        by_scale[scale] = dict(real=reached(study['results'][0]), null_min=null[0],
                              null_median=null[len(null)//2], null_max=null[-1])
    evidence = dict(version='POI_NULL_AUDIT_EVIDENCE_V1', date='2026-11-09',
        status='BOUNDED_DIAGNOSTIC_VERIFIED', base_commit=protocol['base_commit'],
        config_sha256=digest(HERE / 'config.json'),
        source_audit=dict(status=audit['status'], primary_trades=len(trades),
            book_comparisons=sum(d['independent_book_checks'] for d in audit['days']),
            valid_nonpositive_spreads=audit['valid_negative_spreads'],
            entries_over_three_ticks=audit['entries_over_three_ticks'],
            calendar=audit['calendar'], days=audit['days'], limits=audit['limitations']),
        market=dict(status=study['status'], protocol=protocol,
            real=study['results'][0], contrasts=study['contrasts'],
            reachability=by_scale, null_paths=19, native_sources=manifest['sources'],
            limits=study['limits'],
            superseded='study_v1 used the same sign RNG stream across dates; study_v2 reran every path with date-specific seeds. Definitions and model parameters unchanged.'),
        verification=verification,
        sensitivity=dict(status=sensitivity['status'], protocol=read(root/'sensitivity_v1/protocol.json'),
            null_false_positives=sensitivity['null_false_positives'], groups=sensitivity['groups'],
            original_contract=sensitivity['original_edge_diagnostics_v1_status']),
        tests=dict(**suite.attrib, command='pytest: four new diagnostic files, POI trader/interaction, ledger, zone episodes/candidates, relative schedule and canon; see tests.xml'),
        visual=dict(http={k:v for k,v in http.items() if k!='checks'}, manual=manual),
        source_sha256={p.relative_to(repo).as_posix():digest(p) for p in sorted(set(sources))},
        artifact_sha256={p.relative_to(root).as_posix():digest(p) for p in sorted(set(artifacts))},
        admission=dict(fresh_holdout=False, directional_edge=False, economic_edge=False,
                       full_monetary_delta_contract=False, adaptive_policy=False))
    dump(HERE / 'evidence.json', evidence)
    print('Frozen bounded evidence:', len(sources), 'source files;', len(artifacts), 'artifacts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    run(parser.parse_args().root)
