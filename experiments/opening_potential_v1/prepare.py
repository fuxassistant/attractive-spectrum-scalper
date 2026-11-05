"""Join immutable causal origins, new price memory, and separately scanned Y."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import dump, check
from .place import extract_place_features
from .targets import quote_arrays, evaluate_origin

HERE=Path(__file__).resolve().parent


def previous_weekday(day):
    d=date.fromisoformat(day)-timedelta(days=1)
    while d.weekday()>=5:
        d-=timedelta(days=1)
    return str(d)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True)
    ap.add_argument('--dates',nargs='*'); args=ap.parse_args()
    cfg=json.loads((HERE/'config.json').read_text())
    source=ROOT/cfg['input']; out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=False); (out/'days').mkdir()
    manifest=json.loads((source/'manifest.json').read_text())
    for name,sha in manifest['artifacts'].items():
        check(source/name,sha)
    origins=pd.read_parquet(source/'origins.parquet')
    origins=origins.loc[origins.scale.eq(cfg['scale'])].copy()
    if origins.duplicated('t_ns').any():
        raise AssertionError('Physical origin duplicates in chosen scale')
    dates=sorted(origins.date.unique())
    split={day:'train' if i<cfg['split']['initial_days'] else 'validation' if
        i<cfg['split']['initial_days']+cfg['split']['validation_days'] else 'test'
        for i,day in enumerate(dates)}
    if args.dates:
        origins=origins.loc[origins.date.isin(args.dates)]
    dump(out/'config.json',cfg)
    dump(out/'protocol.json',dict(config=cfg,input_manifest_sha256=digest(source/'manifest.json'),
        split=split,selection='Fixed local-scale DRIVE/COUNTER origins, no target selection.',
        source_scope='All dates previously researched. Source X reused, new Y independently scanned.',
        history='Current plus previous 1 or 4 observed consecutive weekdays, reset on contract/exclusion/gap.',
        target='Four fixed plans; clean same-bid path, separate delayed BBO cost scenario.',
        implementation={p.name:digest(p) for p in HERE.glob('*.py') if p.name in ('prepare.py','place.py','targets.py')},
        config_sha256=digest(HERE/'config.json')))
    history=[]; previous=None; rows=[]; receipts=[]
    for day,g in origins.groupby('date',sort=True):
        started=time.perf_counter()
        rec=json.loads((source/'days'/day/'receipt.json').read_text())
        for path,sha in rec['source_hashes'].items():
            check(Path(path),sha)
        market=Path(rec['source'])
        q=pd.read_parquet(market/'quotes.parquet',columns=['available_ns','bid_nano','ask_nano','valid','epoch'])
        excluded=day in cfg['excluded_dates']
        if (previous is None or previous[0]!=previous_weekday(day) or
            previous[1]!=rec['symbol'] or previous[2] or excluded):
            history=[]
        features,state,place_receipt=extract_place_features(q,g,current_date=day,
            contract=rec['symbol'],history_days=history)
        f=g.merge(features,on='origin_id',validate='one_to_one')
        f['split']=split[day]; f['excluded_main']=excluded
        arrays=quote_arrays(q)
        targets=[]
        for origin in f.to_dict('records'):
            for target in evaluate_origin(arrays,origin,int(rec['coverage_end_ns'])):
                target.pop('t_ns',None)
                targets.append(target)
        actions=pd.DataFrame(targets)
        merged=f.merge(actions,on='origin_id',validate='one_to_many')
        merged['take_multiple']=merged['take_R']
        merged['retention_state_index']=-1
        known=merged.full_horizon_known
        hit=known & merged.gain1_reached.eq(1)
        merged.loc[known & ~hit,'retention_state_index']=0
        merged.loc[hit,'retention_state_index']=(1+2*merged.loc[hit,'return_through_zero_after_gain1']
            +merged.loc[hit,'retention_after_gain1']).astype(int)
        merged=merged.sort_values(['t_ns','action_id'],kind='stable').reset_index(drop=True)
        destination=out/'days'/day; destination.mkdir()
        merged.to_parquet(destination/'observations.parquet',index=False)
        with (destination/'place_state.pkl').open('wb') as stream:
            pickle.dump(state,stream,protocol=5)
        r=dict(date=day,source=rec['source'],source_hashes=rec['source_hashes'],
            coverage_end_ns=rec['coverage_end_ns'],origin_rows=len(f),action_rows=len(merged),
            known=int(merged.full_horizon_known.sum()),economic_status=merged.economic_status.value_counts().to_dict(),
            place=place_receipt,observations_sha256=digest(destination/'observations.parquet'),
            state_sha256=digest(destination/'place_state.pkl'),elapsed_seconds=time.perf_counter()-started)
        dump(destination/'receipt.json',r); receipts.append(r); rows.append(merged)
        history=(history+[(day,state)])[-4:]
        previous=(day,rec['symbol'],excluded)
        print(json.dumps({k:r[k] for k in ('date','origin_rows','known','elapsed_seconds')}),flush=True)
    frame=pd.concat(rows,ignore_index=True).sort_values(['t_ns','action_id']).reset_index(drop=True)
    frame.to_parquet(out/'observations.parquet',index=False)
    dump(out/'manifest.json',dict(status='PREPARED_EXPLORATORY',days=len(receipts),receipts=receipts,
        artifacts={'observations.parquet':digest(out/'observations.parquet')},
        source_origins_sha256=digest(source/'origins.parquet')))


if __name__=='__main__':
    main()
