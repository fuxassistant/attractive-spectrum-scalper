"""Seal a finite completed-trial snapshot at the authorized cutoff; fit, seal choices, score and audit once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd


EXPECTED=192
PREFIX='trial_[0-9][0-9][0-9].csv'


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,d):
    tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)


def complete_at(search,deadline,now):
    files=sorted(search.glob(PREFIX))
    if now>=deadline:
        files=[p for p in files if p.stat().st_mtime_ns<=int(deadline.timestamp()*1e9)]
    if any(not 0<=int(p.stem[-3:])<EXPECTED for p in files):raise ValueError('Out-of-menu trial')
    reason='all_192_published' if len(files)==EXPECTED else '10:26_UTC_cutoff' if now>=deadline else None
    return files,reason


def independent_ranking(snapshot,manifest):
    rows=[];shape=None
    for name,h in manifest['trials'].items():
        p=snapshot/name
        if digest(p)!=h:raise ValueError('Changed trial after snapshot: '+name)
        trial=pd.read_csv(p);margins=sorted(trial.margin.unique())
        if margins!=[0.,.04,.12] or trial.date.min()<'2025-12-01' or trial.date.max()>='2026-03-01':raise ValueError('Partial/out-of-period trial '+name)
        if trial.duplicated(['date','organizer','phase','margin']).any():raise ValueError('Duplicate accounting rows '+name)
        d=trial.loc[trial.organizer].groupby(['margin','date'])[['delta','known']].sum()
        if shape is None:shape=d.index
        if not shape.equals(d.index):raise ValueError('Missing fold support '+name)
        for margin,zz in d.groupby(level='margin'):
            x=(zz.delta/zz.known.clip(lower=1)).to_numpy()
            score=float(np.mean(x)-.5*np.std(x,ddof=1)/np.sqrt(len(x)))
            rows.append((int(p.stem[-3:]),float(margin),score))
    return pd.DataFrame(rows,columns=['id','margin','score']).sort_values(['score','id','margin'],ascending=[False,True,False]).reset_index(drop=True)


def verify_published(snapshot,search):
    m=json.loads((snapshot/'manifest.json').read_text());rank=independent_ranking(snapshot,m)
    official=pd.read_csv(snapshot/'development_ranking.csv');data=json.loads((snapshot/'freeze.json').read_text())
    if len(rank)!=m['completed_specs']*3 or data['completed_trials']!=m['completed_specs']:
        raise ValueError('Frozen count differs from snapshot')
    if not np.array_equal(rank[['id','margin']],official[['id','margin']]) or not np.allclose(rank.score,official.score,rtol=0,atol=1e-12):
        raise ValueError('Official ranking differs from independently recomputed snapshot ranking')
    if int(rank.iloc[0].id)!=int(data['spec']['id']) or rank.iloc[0].margin!=data['margin'] or data['rank_sha256']!=digest(snapshot/'development_ranking.csv'):
        raise ValueError('Frozen policy differs from frozen best row')
    for name in ['development_ranking.csv','freeze.json']:
        if (search/name).exists():
            if digest(search/name)!=digest(snapshot/name):raise ValueError('Search root already contains a different freeze')
        else:
            temp=search/(name+'.publishing');shutil.copyfile(snapshot/name,temp);temp.replace(search/name)
    return dict(completed_specs=m['completed_specs'],candidate_margins=len(rank),top_id=int(rank.iloc[0].id),
        top_margin=float(rank.iloc[0].margin),top_score=float(rank.iloc[0].score),
        max_abs_ranking_error=float(np.max(abs(rank.score-official.score))),snapshot_sha256=digest(snapshot/'manifest.json'),
        ranking_sha256=digest(search/'development_ranking.csv'),freeze_sha256=digest(search/'freeze.json'))


def watcher(study,search,deadline):
    if deadline.tzinfo is None:raise ValueError('Expected an explicit UTC deadline')
    deadline=deadline.astimezone(timezone.utc);snapshot=search/'cutoff_snapshot_v1';manifest=snapshot/'manifest.json'
    if not manifest.exists():
        if (search/'freeze.json').exists():raise FileExistsError('Unexpected freeze before this snapshot')
        last=None
        while True:
            now=datetime.now(timezone.utc); paths,trigger=complete_at(search,deadline,now)
            if trigger:break
            if last is None or len(paths)//10!=last//10:
                print('PRE_MARCH_WAIT',now.isoformat(),len(paths),'of',EXPECTED,flush=True)
            last=len(paths)
            time.sleep(max(.03,min(25.,(deadline-now).total_seconds())))
        if not paths:raise ValueError('No completed pre-March receipts')
        snapshot.mkdir(exist_ok=False)
        shutil.copyfile(search/'protocol.json',snapshot/'protocol.json')
        copies={}
        for src in paths:
            dest=snapshot/src.name;shutil.copyfile(src,dest);h=digest(dest)
            if h!=digest(src):raise ValueError('Source changed during snapshot: '+src.name)
            copies[src.name]=h
        payload=dict(captured_utc=now.isoformat(),deadline_utc=deadline.isoformat(),trigger=trigger,completed_specs=len(paths),
            expected=EXPECTED,missing_spec_ids=sorted(set(range(EXPECTED))-{int(p.stem[-3:]) for p in paths}),
            source_protocol_sha256=digest(snapshot/'protocol.json'),trials=copies,
            pending_files_at_capture=[p.name for p in search.glob('trial_*.partial')],
            semantics='Atomic trial_XXX.csv publications only. Incomplete work or later publication cannot enter the ranking.')
        write(manifest,payload)
    now=datetime.now(timezone.utc);m=json.loads(manifest.read_text());hashes=m['trials']
    if not (m['completed_specs']==EXPECTED or now>=deadline) or set(hashes)!={p.name for p in snapshot.glob(PREFIX)}:
        raise ValueError('Too early or snapshot membership changed')
    from . import profit_search,profit_stability,profit_evaluate,profit_report,profit_verify
    proto=json.loads((snapshot/'protocol.json').read_text())
    if len(proto['specs'])!=EXPECTED or proto['code']!=digest(Path(profit_search.__file__)):raise ValueError('Different search program/menu')
    independent_ranking(snapshot,m)
    if not (snapshot/'freeze.json').exists():
        print('FREEZING',now.isoformat(),len(hashes),flush=True)
        profit_search.freeze(study,snapshot)
    proof=verify_published(snapshot,search);write(snapshot/'ranking_verification.json',proof)
    print('RANKING_VERIFIED',json.dumps(proof),flush=True)
    stability=search.parent/'profit_stability_final'
    if not (stability/'stability.json').exists():profit_stability.audit(snapshot,stability)
    stable=json.loads((stability/'stability.json').read_text())
    if stable['trial_hashes']!=hashes:raise ValueError('Multiplicity check uses another trial set')
    final=search/'final_v1'
    if not (final/'prepared.json').exists():
        print('PREPARING_MODEL',datetime.now(timezone.utc).isoformat(),flush=True)
        profit_evaluate.prepare(study,snapshot,final)
    if not (final/'seal.json').exists():
        print('SEALING_PROJECTED_INPUT_CHOICES',datetime.now(timezone.utc).isoformat(),flush=True)
        profit_evaluate.seal(study,final)
    if not (final/'score_receipt.json').exists():
        print('SCORING_AFTER_CHOICE_SEAL',datetime.now(timezone.utc).isoformat(),flush=True)
        profit_evaluate.score(study,final)
    economics=search/'economics_v1'
    if not (economics/'receipt.json').exists():profit_report.write(study,final,economics)
    if not (final/'native_audit_all.json').exists():
        raw=profit_verify.verify(study,'all',freeze=final/'seal.json');write(final/'native_audit_all.json',raw)
    if json.loads((final/'native_audit_all.json').read_text())['status']!='PASS':raise ValueError('Full independent native verification did not pass')
    result=dict(status='COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),**proof,
        score_sha256=digest(final/'score_receipt.json'),economics_sha256=digest(economics/'receipt.json'),
        native_sha256=digest(final/'native_audit_all.json'),stability_sha256=digest(stability/'stability.json'),
        late_published_trials=sorted({p.name for p in search.glob(PREFIX)}-set(hashes)))
    write(search/'finalization_receipt.json',result);print('FIRST_PROFIT_DONE',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('search',type=Path)
    p.add_argument('--deadline',default='2026-11-18T10:26:00+00:00');a=p.parse_args()
    watcher(a.study,a.search,datetime.fromisoformat(a.deadline))
