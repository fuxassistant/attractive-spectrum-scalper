"""Frozen two-day mechanical study with direction and activity controls."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from experiments.poi_interaction_v1.prepare import arrays, dump, digest, safe
from .policy import evaluate_contact
from .execution import simulate_trade
from .portfolio import replay, describe, chosen_side

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
NS=10**9


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def summarize_trials(rows, lookup, direction, seed=0, quantity_oz=100):
    records=[lookup[(r['origin_id'],chosen_side(r,direction,seed))] for r in rows]
    return describe(records,quantity_oz)


def coin_summary(values):
    if any(x is None for x in values):return dict(complete=False,seeds=len(values),quantiles=None)
    return dict(complete=True,seeds=len(values),quantiles={str(p):float(np.quantile(values,p)) for p in (.05,.5,.95)})


def pick_scenes(decisions, gates, count):
    """Stratify observable final decisions, never outcomes, PnL or excursions."""
    buckets={}
    for r in decisions:
        gate=gates.get(r['origin_id'],'NO_SIGNAL')
        key=r['reason']+':'+str(r.get('tactic'))+':'+gate
        buckets.setdefault(key,[]).append(r)
    ordered=[sorted(v,key=lambda r:hashlib.sha256(r['origin_id'].encode()).hexdigest()) for _,v in sorted(buckets.items())]
    chosen=[]
    for rank in range(count):
        for bucket in ordered:
            if rank<len(bucket):chosen.append(bucket[rank]['origin_id'])
            if len(chosen)>=count:return chosen
    return chosen


def run(out):
    cfg=read(HERE/'config.json');src=ROOT/cfg['source_study'];out=Path(out)
    out.mkdir(parents=True,exist_ok=False);(out/'scenes').mkdir()
    dump(out/'protocol.json',dict(config=cfg,config_sha256=digest(HERE/'config.json'),
        status='FROZEN_BEFORE_RUN',base_commit='b5b2963',
        scene_selection='Decision reason/tactic/account gate then immutable-origin hash; no profit selection',
        bounds='Previously researched archive. Fixed parameters. Native BID then separate hypothetical BBO execution.'))
    decisions=[];past_by_id={};native={};source_receipts=[]
    paired={m:{} for m in ('bid','bbo')};contact={m:{} for m in ('bid','bbo')};base_rows=[]
    loose_paired={m:{} for m in ('bid','bbo')};loose_decisions=[]
    loose_config={**cfg['policy'],'min_prior_visits':1,'min_previous_dwell_seconds':0,
                  'min_recent_three_dwell_seconds':0,'max_previous_departure_age_seconds':86400}
    started=time.perf_counter()
    for date in cfg['dates']:
        receipt=read(src/'days'/date/'receipt.json');path=Path(receipt['source'])
        assert digest(path)==receipt['source_sha256']
        obs_path=src/'days'/date/'observations.parquet'
        assert digest(obs_path)==receipt['artifacts']['observations.parquet']
        q=pd.read_parquet(path,columns=['available_ns','bid_nano','ask_nano','valid','epoch','source_ordinal'])
        a=arrays(q);coverage=int(receipt['coverage_end_ns'])-1;native[date]=(q,coverage)
        rows=pd.read_parquet(obs_path).to_dict('records')
        source_receipts.append(dict(date=date,quotes=len(q),contacts=len(rows),source=str(path),
            source_sha256=digest(path),observations_sha256=digest(obs_path),coverage_end_ns=coverage))
        cutoff=int(pd.Timestamp(date+'T'+cfg['session']['last_signal_utc']+':00Z').value)
        for n,past in enumerate(rows):
            oid=past['origin_id'];past_by_id[oid]=past
            d=evaluate_contact(a,past,coverage,config=cfg['policy'],signal_cutoff_ns=cutoff)
            d.update(date=date);decisions.append(d)
            if d['status']=='SIGNAL':
                for side in (-1,1):
                    for mode in paired:
                        paired[mode][(oid,side)]=simulate_trade(a,int(d['decision_index']),side,coverage,
                            cfg['execution'],mode=mode,decision_ns=int(d['decision_ns']))
            loose=evaluate_contact(a,past,coverage,config=loose_config,signal_cutoff_ns=cutoff)
            loose.update(date=date);loose_decisions.append(loose)
            if loose['status']=='SIGNAL':
                if d['status']=='SIGNAL':
                    assert all(d[k]==loose[k] for k in ('decision_ns','decision_index','side'))
                for mode in loose_paired:
                    key=(oid,loose['side'])
                    loose_paired[mode][key]=paired[mode].get(key) or simulate_trade(a,int(loose['decision_index']),
                        int(loose['side']),coverage,cfg['execution'],mode=mode,decision_ns=int(loose['decision_ns']))
            # Immediate controls use t0-only qualification, never later success.
            if int(past['t_ns'])<cutoff:
                base=dict(origin_id=oid,date=date,status='SIGNAL',side=int(past['approach_side']),
                          tactic='CONTACT_FADE',decision_ns=int(past['t_ns']),decision_ordinal=int(past['source_ordinal']),
                          qualified=bool(d['qualified']))
                base_rows.append(base)
                for mode in contact:
                    contact[mode][(oid,base['side'])]=simulate_trade(a,int(past['origin_index']),base['side'],coverage,
                        cfg['execution'],mode=mode,decision_ns=int(past['t_ns']))
            if n and n%500==0:print(json.dumps(dict(date=date,processed=n)),flush=True)
        print(json.dumps(dict(date=date,contacts=len(rows),phase='POLICY_AND_EXECUTION_DONE')),flush=True)
    signals=[r for r in decisions if r['status']=='SIGNAL'];qual_base=[r for r in base_rows if r['qualified']]
    accounts={};comparisons={};days={};cooldown=cfg['portfolio']['cooldown_seconds'];qty=cfg['execution']['quantity_oz']
    for mode in paired:
        ac={};tr={}
        for direction in ('policy','reverse','long','short'):
            ac[direction]=replay(signals,paired[mode],direction=direction,cooldown_seconds=cooldown,quantity_oz=qty)
            tr[direction]=summarize_trials(signals,paired[mode],direction,quantity_oz=qty)
        coin_accounts=[];coin_trials=[]
        for seed in range(cfg['random_seeds']):
            coin_accounts.append(replay(signals,paired[mode],direction='coin',seed=seed,cooldown_seconds=cooldown,quantity_oz=qty)['summary'])
            coin_trials.append(summarize_trials(signals,paired[mode],'coin',seed,qty))
        ac['qualified_contact_immediate_fade']=replay(qual_base,contact[mode],cooldown_seconds=cooldown,quantity_oz=qty)
        ac['all_contacts_immediate_fade']=replay(base_rows,contact[mode],cooldown_seconds=cooldown,quantity_oz=qty)
        ac['same_reaction_without_place_quality']=replay(loose_decisions,loose_paired[mode],cooldown_seconds=cooldown,quantity_oz=qty)
        accounts[mode]=ac
        comparisons[mode]=dict(independent_common_signals=tr,
            sequential={k:v['summary'] for k,v in ac.items()},
            coins_sequential=coin_summary([v['total_net_per_oz'] for v in coin_accounts]),
            coins_common_signals=coin_summary([v['total_net_per_oz'] for v in coin_trials]),
            wait=dict(orders=0,total_net_per_oz=0,total_net_usd=0))
        dump(out/f'{mode}_coin_accounts.json',coin_accounts);dump(out/f'{mode}_coin_trials.json',coin_trials)
        for date in cfg['dates']:
            ds=[d for d in signals if d['date']==date]
            days.setdefault(date,{})[mode]=dict(
                independent=describe([paired[mode][(r['origin_id'],r['side'])] for r in ds],qty),
                sequential=describe([r for r in ac['policy']['records'] if r['date']==date],qty))
    gate_details={mode:{g['origin_id']:g for g in accounts[mode]['policy']['gates']} for mode in accounts}
    gate_maps={mode:{oid:g['status'] for oid,g in records.items()} for mode,records in gate_details.items()}
    ids=pick_scenes(decisions,gate_maps['bid'],cfg['scene_count'])
    dump(out/'scene_selection.json',dict(origin_ids=ids,selection='Decision/tactic/account state and hash; no outcome input'))
    catalogs=[];by_id={r['origin_id']:r for r in decisions}
    for k,oid in enumerate(ids,1):
        past=past_by_id[oid];q,coverage=native[past['date']];t0=int(past['t_ns']);qt=q.available_ns.to_numpy()
        start=max(0,int(np.searchsorted(qt,min(t0-300*NS,int(past['previous_arrival_ns'])),'left'))-1)
        stop=int(np.searchsorted(qt,t0+240*NS,'right'))
        sid=f'trader_{k:02d}';localpast={**past,'origin_index':int(past['origin_index'])-start}
        packet=dict(past=localpast,source_offset=start,coverage_end_ns=coverage,
            machine=by_id[oid],portfolio={mode:gate_maps[mode].get(oid,'NO_SIGNAL') for mode in gate_maps},
            account_context={mode:gate_details[mode].get(oid) for mode in gate_details},
            outcomes={mode:paired[mode].get((oid,by_id[oid]['side'])) for mode in paired},
            selection='Observable decision stratification before examining trade results; no claim of blind prediction')
        dump(out/'scenes'/f'{sid}.json',packet);q.iloc[start:stop].to_parquet(out/'scenes'/f'{sid}.parquet',index=False)
        catalogs.append(dict(id=sid,title=f'{past["date"]} · {pd.Timestamp(t0,unit="ns",tz="UTC").strftime("%H:%M:%S")} UTC',
            subtitle='Подход снизу' if past['approach_side']==-1 else 'Подход сверху'))
    dump(out/'catalog.json',dict(scenes=catalogs,protocol=cfg))
    dump(out/'decisions.json',decisions);dump(out/'accounts.json',accounts)
    dump(out/'without_place_quality_decisions.json',loose_decisions)
    for mode in paired:
        dump(out/f'{mode}_paired.json',[{**value,'origin_id':key[0],'side':key[1]} for key,value in paired[mode].items()])
    summary=dict(status='MECHANICAL_REPLAY_NO_TRAINING',scope=cfg['scope'],counts=dict(
        contacts=len(decisions),qualified=sum(d['qualified'] for d in decisions),signals=len(signals),
        status=dict(Counter(d['status'] for d in decisions)),reasons=dict(Counter(d['reason'] for d in decisions)),
        tactics=dict(Counter(d['tactic'] for d in signals))),metrics=comparisons,days=days,
        ablation=dict(without_place_quality_signals=sum(d['status']=='SIGNAL' for d in loose_decisions),
                      parameters=loose_config),
        limitations=['Two archive dates, no unseen validation or adaptation.',
            'Native BBO derives from MBO; order-flow and depth features are not used.',
            'Independent trials overlap; account comparisons have differing occupancy.',
            'Fee is a hypothetical scenario; depth, impact, margin and queue not modeled.',
            'Only existing repeated contacts: approaches without contact are not enumerated.'],
        elapsed_seconds=time.perf_counter()-started)
    dump(out/'summary.json',summary)
    dump(out/'manifest.json',dict(status='COMPLETE_MECHANICAL_AUDIT',sources=source_receipts,
        config_sha256=digest(HERE/'config.json'),artifacts={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()},
        code_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in HERE.glob('*.py')}))
    print(json.dumps(safe(summary),ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
