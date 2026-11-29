"""Verify prepared POI evidence and describe outcomes without a prediction claim."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from experiments.zone_episode_lab.episodes import NS, build_episodes
from .prepare import admit_contacts, dump, safe, select_scenes


X_COLUMNS = {
    'origin_id','date','t_ns','source_ordinal','origin_index','episode_id',
    'zone_low_nano','admitted','reason','zone_high_nano','approach_side','poi_id',
    'poi_available_ns','support_segment_id','approach_start_ns','origin_bid_nano',
    'epoch','previous_arrival_ns','previous_departure_ns',
    'previous_departure_price_nano','previous_dwell_seconds','previous_duration_seconds',
    'prior_visits','absence_seconds','approach_seconds','approach_path_per_oz',
    'position_in_zone','spread_per_oz','prior_visits_json',
}
INTEGER_X = {
    't_ns','source_ordinal','origin_index','episode_id','zone_low_nano','zone_high_nano',
    'approach_side','poi_available_ns','support_segment_id','approach_start_ns',
    'origin_bid_nano','epoch','previous_arrival_ns','previous_departure_ns',
    'previous_departure_price_nano','prior_visits',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_x(frame):
    require(set(frame.columns)==X_COLUMNS,'X whitelist changed: '+str(set(frame.columns)^X_COLUMNS))
    require(not frame.origin_id.duplicated().any(),'Duplicate origin identities')
    require(frame.admitted.all() and frame.reason.eq('ADMITTED').all(),'Nonadmitted row in X')
    for name in INTEGER_X:
        require(frame[name].dtype==np.dtype('int64'),'Noninteger identity/clock: '+name)
    require((frame.poi_available_ns<frame.approach_start_ns).all(),'POI unavailable before approach')
    require((frame.previous_departure_ns<frame.approach_start_ns).all(),'Approach not separated from departure')
    require((frame.approach_start_ns<=frame.t_ns).all(),'Future approach start')
    require(((frame.zone_low_nano<=frame.origin_bid_nano)&
             (frame.origin_bid_nano<frame.zone_high_nano)).all(),'Origin outside BID band')
    history_count=0
    for item in frame.itertuples():
        histories=json.loads(item.prior_visits_json)
        require(1<=len(histories)<=3,'Incorrect completed history quota')
        for history in histories:
            require(set(history)=={'start_ns','end_ns','dwell_seconds','outcome'},'History schema drift')
            require(history['start_ns']<history['end_ns']<item.t_ns,'History not mature before origin')
            require(history['outcome'] in ('PASS_UP','PASS_DOWN','REJECT_UP','REJECT_DOWN'),
                    'Unsupported historical outcome')
            history_count+=1
    return dict(rows=len(frame),columns=sorted(X_COLUMNS),completed_history_records=history_count,
                current_episode_future_columns_allowed=False)


def scene_summary(identity, packet, tape):
    target=packet['target']; origin=target['origin_ns']; first=target['observed_first']
    residual=target['residual']['observed_first']; index=int(packet['origin_local_index'])
    require(int(tape.available_ns.iloc[index])==origin,'Scene local origin clock mismatch')
    require(int(tape.source_ordinal.iloc[index])==target['origin_source_ordinal'],'Scene local ordinal mismatch')
    require(int(tape.bid_nano.iloc[index])==target['entry_bid_nano'],'Scene local BID mismatch')
    sequence=[dict(event=x['event'],onset_seconds=(x['onset_ns']-origin)/NS,
                   confirm_seconds=(x['confirm_ns']-origin)/NS) for x in target['shadow_transitions']]
    later=[x['event'] for x in target['shadow_transitions']
           if first['confirm_ns'] is not None and x['confirm_ns']>first['confirm_ns']]
    tail=tape.iloc[index:]
    complete=target['full_horizon_known']
    return dict(id=identity,synthetic=bool(packet['synthetic']),
        origin_id=packet['past']['origin_id'],approach_side=packet['past']['approach_side'],
        position_in_zone=packet['past']['position_in_zone'],
        first_label=target['first_training_label'],observed_first=first['event'],
        first_seconds=None if first['confirm_ns'] is None else (first['confirm_ns']-origin)/NS,
        residual_label=target['residual']['training_label'],
        residual_seconds=None if residual['confirm_ns'] is None else (residual['confirm_ns']-origin)/NS,
        later_pass='PASS' in later,later_reject='REJECT' in later,
        first_accept_then_pass=first['event']=='ACCEPT_IN' and 'PASS' in later,
        first_accept_then_reject=first['event']=='ACCEPT_IN' and 'REJECT' in later,
        full_horizon_known=complete,censor_reason=target['censor_reason'],
        full_path_up_usd_oz=(int(tail.bid_nano.max())-target['entry_bid_nano'])/NS if complete else None,
        full_path_down_usd_oz=(target['entry_bid_nano']-int(tail.bid_nano.min()))/NS if complete else None,
        shadow_transitions=sequence)


def describe(targets, observations, horizon_seconds):
    labels=Counter(t['first_training_label'] for t in targets)
    by_label={}
    relative=Counter(); absolute=Counter()
    for label,count in sorted(labels.items()):
        rows=[t for t in targets if t['first_training_label']==label]
        times=[(t['observed_first']['confirm_ns']-t['origin_ns'])/NS for t in rows
               if t['observed_first']['confirm_ns'] is not None]
        by_label[label]=dict(count=count,
            first_time_seconds=dict(p25=float(np.quantile(times,.25)),median=float(np.median(times)),
                                    p75=float(np.quantile(times,.75))) if times else None)
    acceptance=[]
    for target in targets:
        first=target['observed_first']; residual=target['residual']['training_label']
        absolute[(target['first_training_label'],residual)]+=1
        relation=('TOWARD_APPROACH_SIDE' if (residual=='UP' and target['approach_side']==1) or
                  (residual=='DOWN' and target['approach_side']==-1) else
                  'THROUGH_POI' if residual in ('UP','DOWN') else residual)
        relative[(target['first_training_label'],relation)]+=1
        if target['first_training_label']=='ACCEPT_IN':
            later={x['event'] for x in target['shadow_transitions'] if x['confirm_ns']>first['confirm_ns']}
            acceptance.append(('PASS' in later,'REJECT' in later))
    confirmed_times=[(t['observed_first']['confirm_ns']-t['origin_ns'])/NS for t in targets
                     if t['first_training_label'] in ('REJECT','PASS','ACCEPT_IN')]
    cdf=[]
    for threshold in (10,30,60,120,300):
        if threshold>horizon_seconds:continue
        at_deadline=threshold==horizon_seconds
        count=sum(t<threshold if at_deadline else t<=threshold for t in confirmed_times)
        cdf.append(dict(seconds=threshold,comparison='<' if at_deadline else '<=',
                        resolved_count=count,denominator=len(targets),fraction=count/len(targets)))
    dwell=observations.previous_dwell_seconds
    return dict(total=len(targets),first_label_counts=dict(labels),by_first_label=by_label,
        first_event_cdf=cdf,
        previous_visit_dwell_seconds=dict(mean=float(dwell.mean()),median=float(dwell.median()),
            minimum=float(dwell.min()),zero_count=int(dwell.eq(0).sum()),
            below_point_one_count=int(dwell.lt(.1).sum()),denominator=len(dwell)),
        accept_inside_later=dict(denominator=len(acceptance),
            pass_count=sum(x[0] for x in acceptance),reject_count=sum(x[1] for x in acceptance),
            both=sum(x[0] and x[1] for x in acceptance),
            neither=sum(not x[0] and not x[1] for x in acceptance),
            note='Later within the same frozen horizon; pass/reject counts overlap.'),
        structural_vs_absolute_residual=[dict(structural=s,residual=r,count=n)
                                        for (s,r),n in sorted(absolute.items())],
        structural_vs_relative_residual=[dict(structural=s,residual_relation=r,count=n)
                                        for (s,r),n in sorted(relative.items())],
        interpretation='Descriptive conditional frequencies on exposed dates. Different boundaries and '
                       'confirmation rules; not model accuracy, calibrated probabilities or trading edge.')


def verify(data, out):
    data=Path(data);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    manifest=read(data/'manifest.json');protocol=read(data/'protocol.json');cfg=protocol['config']
    require(manifest['status']=='PREPARED_NO_MODEL','Wrong preparation stage')
    checked=[];normalized={}
    for name,wanted in manifest['artifacts'].items():
        path=data/name
        require(path.resolve().is_relative_to(data.resolve()),'Artifact escapes study root')
        require(path.is_file() and digest(path)==wanted,'Artifact hash mismatch: '+name)
        checked.append(name)
        canonical=name.replace('\\','/')
        require(canonical not in normalized or normalized[canonical]==wanted,'Conflicting duplicate artifact identity')
        normalized[canonical]=wanted
    actual={str(p.relative_to(data)).replace('\\','/') for p in data.rglob('*') if p.is_file() and p.name!='manifest.json'}
    require(set(normalized)<=actual,'Missing study artifacts')
    unmanifested=sorted(actual-set(normalized))
    require(digest(ROOT/'data/derived/full_mbo_v1/training_catalog.json')==protocol['training_catalog_sha256'],
            'Training catalog identity drift')
    require(digest(Path(__file__).with_name('config.json'))==protocol['config_sha256'],'Config identity drift')
    observations=pd.read_parquet(data/'observations.parquet');x_receipt=verify_x(observations)
    targets=[];prefix_checks=[];source_checks=[];day_frames=[];chosen=[]
    for day_receipt in manifest['receipts']:
        date=day_receipt['date']; day=data/'days'/date
        require(read(day/'receipt.json')==day_receipt,'Day receipt differs from root manifest')
        for name,wanted in day_receipt['artifacts'].items():
            require(digest(day/name)==wanted,'Day artifact hash mismatch: '+date+'/'+name)
        qpath=Path(day_receipt['source']); market=qpath.parent
        require(digest(qpath)==day_receipt['source_sha256'],'Native quote SHA mismatch: '+date)
        require(digest(market/'manifest.json')==day_receipt['source_manifest_sha256'],'Native manifest SHA mismatch')
        native_manifest=read(market/'manifest.json')
        require(native_manifest['payloads']['quotes.parquet']==day_receipt['source_sha256'],'Native lineage mismatch')
        q=pd.read_parquet(qpath,columns=['available_ns','bid_nano','ask_nano','valid','epoch','source_ordinal'])
        frame=pd.read_parquet(day/'observations.parquet');verify_x(frame);day_frames.append(frame)
        source_checks.append(dict(date=date,quotes=len(q),source=str(qpath),sha256=day_receipt['source_sha256']))
        require(len(q)==day_receipt['quotes'] and len(frame)==day_receipt['origins'],'Source/day count mismatch')
        selected=read(day/'scene_selection.json')
        require(selected==select_scenes(frame,cfg['scene_count_per_day']),'Scene X-only selection changed')
        chosen.extend(selected)
        local_targets=read(day/'targets.json')
        require([t['origin_id'] for t in local_targets]==frame.origin_id.tolist(),'X/Y origin alignment mismatch')
        by_id=frame.set_index('origin_id')
        for target in local_targets:
            r=by_id.loc[target['origin_id']]
            require(target['origin_ns']==int(r.t_ns) and target['origin_index']==int(r.origin_index),'Target origin mismatch')
            require(target['origin_source_ordinal']==int(r.source_ordinal),'Target source ordinal mismatch')
            require(target['entry_bid_nano']==int(r.origin_bid_nano),'Target entry price mismatch')
            require(target['maturity_ns']==int(r.t_ns)+cfg['horizon_seconds']*NS,'Target feedback maturity mismatch')
            require(target['approach_side']==int(r.approach_side),'Target approach direction mismatch')
            expected_unknown=not target['full_horizon_known']
            require((target['first_training_label']=='UNKNOWN')==expected_unknown,'Structural censoring mismatch')
            require((target['residual']['training_label']=='UNKNOWN')==expected_unknown,'Residual censoring mismatch')
        targets.extend(local_targets)
        for position in sorted({0,len(frame)//2}):
            expected=frame.iloc[position];index=int(expected.origin_index)
            # Exact source publication prefix: no later equal-nanosecond rows.
            prefix=q.iloc[:index+1].copy()
            events,episodes=build_episodes(prefix,price_basis='bid',bin_ticks=cfg['bin_ticks'],
                departure_ticks=cfg['departure_ticks'],symmetric_departure=cfg['symmetric_departure'],
                confirmation_seconds=cfg['confirmation_seconds'],max_quote_age_seconds=cfg['max_quote_age_seconds'])
            _,rebuilt=admit_contacts(prefix,events,episodes,date=date,
                selection_ns=day_receipt['selection_available_ns'],config=cfg)
            match=rebuilt.loc[rebuilt.origin_id.eq(expected.origin_id)]
            require(len(match)==1,'Origin absent from exact native prefix')
            pd.testing.assert_series_equal(expected,match.iloc[0],check_names=False)
            prefix_checks.append(dict(date=date,origin_id=expected.origin_id,source_rows=index+1,
                source_ordinal=int(expected.source_ordinal),all_x_fields_equal=True))
        print(json.dumps(dict(date=date,phase='VERIFIED_NATIVE_AND_PREFIX',prefixes=2)),flush=True)
    pd.testing.assert_frame_equal(observations,pd.concat(day_frames,ignore_index=True))
    catalog=read(data/'catalog.json');scenes=[];native_origins=[]
    for entry in catalog['scenes']:
        packet=read(data/'scenes'/f'{entry["id"]}.json')
        require(bool(entry['synthetic'])==bool(packet['synthetic']),'Scene source type mismatch')
        tape=pd.read_parquet(data/'scenes'/f'{entry["id"]}.parquet')
        if not entry['synthetic']:
            native_origins.append(packet['past']['origin_id'])
            expected=observations.loc[observations.origin_id.eq(packet['past']['origin_id'])].iloc[0]
            require(safe(expected.to_dict())==packet['past'],'Native scene X mismatch')
        require(not any(word in (entry['title']+' '+entry['subtitle']).upper()
                        for word in ('REJECT','ACCEPT_IN','PASS','UNKNOWN','NONE')),
                'Public catalog exposes target label')
        scenes.append(scene_summary(entry['id'],packet,tape))
    require(set(native_origins)==set(chosen) and len(native_origins)==len(chosen),'Native scene selection mismatch')
    controls=read(data/'synthetic_receipt.json')
    require(sum(s['synthetic'] for s in scenes)==len(controls['cases']),'Synthetic controls missing')
    require('pre_challenge_catalog_sha256' in manifest,'Missing catalog extension lineage')
    source_files=sorted(p for p in Path(__file__).parent.rglob('*') if p.is_file() and
                        (p.suffix in ('.py','.js','.css','.html') or p.name=='config.json') and
                        '__pycache__' not in p.parts)
    source_files.append(ROOT/'experiments/zone_episode_lab/episodes.py')
    receipt=dict(status='VERIFIED_DESCRIPTIVE_ONLY',verified_utc=datetime.now(timezone.utc).isoformat(),
        study=str(data.resolve()),study_manifest_sha256=digest(data/'manifest.json'),
        protocol_sha256=digest(data/'protocol.json'),artifact_hashes_checked=len(checked),
        unique_artifact_paths_checked=len(normalized),unmanifested_files=unmanifested,
        catalog_hash_verified=digest(data/'catalog.json'),pre_challenge_catalog_sha256=manifest['pre_challenge_catalog_sha256'],
        x_schema=x_receipt,native_sources=source_checks,exact_native_prefix_checks=prefix_checks,
        descriptive=describe(targets,observations,cfg['horizon_seconds']),scenes=scenes,
        source_code_sha256={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in source_files},
        boundaries=['No model or learning run.','Native counts exclude seven constructed controls.',
                    'Previously researched dates; no untouched holdout.',
                    'Native support admission does not reuse prior feature entry_allowed certification.',
                    'Four exact native prefixes test all X fields; this is not exhaustive prefix testing.',
                    'Later PASS/REJECT after ACCEPT_IN are overlapping future path descriptions, not profits.'])
    dump(out,receipt)
    print(json.dumps(dict(status=receipt['status'],origins=len(observations),artifacts=len(checked),
        prefix_checks=len(prefix_checks),native_scenes=len(native_origins),synthetic_scenes=len(controls['cases']),
        receipt=str(out))),flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='research_results/poi_interaction_v1/study_v1')
    parser.add_argument('--out',default='research_results/poi_interaction_v1/verification/receipt.json')
    args=parser.parse_args()
    verify(args.data,args.out)
