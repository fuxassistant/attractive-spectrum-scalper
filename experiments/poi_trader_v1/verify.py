"""Independent artifact/account audit plus full causal policy replay.

The policy is rerun on native sources and exact publication prefixes. Financial
totals, order admission, coin sides and censoring are recomputed here without
calling portfolio.describe/replay. This is verification of a fixed exposed-data
experiment, not independent validation of predictive or executable edge.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_interaction_v1.prepare import dump, digest, safe
from .policy import evaluate_contact, quote_arrays
from .study import pick_scenes

ROOT=Path(__file__).resolve().parents[2]
NS=1_000_000_000


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition,message):
    if not condition:raise AssertionError(message)


def assert_values(expected,actual,path='value'):
    """Compare integer clocks exactly and aggregate floating results tolerantly."""
    if isinstance(expected,dict):
        require(isinstance(actual,dict),path+' not a dictionary')
        for key,value in expected.items():
            require(key in actual,path+'.'+key+' missing')
            assert_values(value,actual[key],path+'.'+key)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(expected)==len(actual),path+' length')
        for index,(a,b) in enumerate(zip(expected,actual)):assert_values(a,b,f'{path}[{index}]')
    elif isinstance(expected,float):
        require(isinstance(actual,(int,float)) and not isinstance(actual,bool) and
                math.isfinite(actual) and math.isclose(expected,actual,rel_tol=1e-10,abs_tol=1e-8),
                f'{path}: {actual!r} != {expected!r}')
    elif isinstance(expected,bool):
        require(isinstance(actual,bool) and expected==actual,path+' boolean mismatch')
    elif isinstance(expected,int):
        require(isinstance(actual,int) and not isinstance(actual,bool) and expected==actual,path+' integer mismatch')
    else:require(expected==actual,f'{path}: {actual!r} != {expected!r}')


def independent_summary(records,quantity_oz):
    """Scalar accounting oracle: an unknown trade can never become zero profit."""
    values=[];complete=[];unknown=[];empty=[]
    for row in records:
        require(row['status'] in ('COMPLETE','CENSORED','EMPTY'),'Unknown execution status')
        if row['status']=='COMPLETE':
            require(all(isinstance(row[k],(int,float)) and math.isfinite(row[k])
                        for k in ('net_per_oz','gross_per_oz','net_pnl','gross_pnl','holding_seconds')),
                    'Complete record missing money/time')
            require(row['settled_ns'] is not None,'Complete trade is not settled')
            assert_values(float(row['net_per_oz']*quantity_oz),row['net_pnl'],'record.net_pnl')
            assert_values(float(row['gross_per_oz']*quantity_oz),row['gross_pnl'],'record.gross_pnl')
            assert_values(float(row['gross_per_oz']-row['fee_per_oz']),row['net_per_oz'],'record.net_per_oz')
            values.append(float(row['net_per_oz']));complete.append(row)
        else:
            for field in ('net_per_oz','gross_per_oz','net_pnl','gross_pnl','holding_seconds'):
                require(row[field] is None,'Unresolved/empty trade fabricated '+field)
            (unknown if row['status']=='CENSORED' else empty).append(row)
    total=math.fsum(values);win=math.fsum(v for v in values if v>0);loss=-math.fsum(v for v in values if v<0)
    equity=peak=drawdown=0.
    for value in values:
        equity+=value;peak=max(peak,equity);drawdown=max(drawdown,peak-equity)
    return dict(orders=len(records),complete=len(complete),empty=len(empty),censored=len(unknown),
        fully_observed=not unknown,realized_net_per_oz=total,total_net_per_oz=None if unknown else total,
        total_net_usd=None if unknown else total*quantity_oz,
        mean_net_per_oz=total/len(values) if values else None,
        win_fraction=sum(v>0 for v in values)/len(values) if values else None,
        wins=sum(v>0 for v in values),losses=sum(v<0 for v in values),flat=sum(v==0 for v in values),
        profit_factor=win/loss if loss else None,realized_max_drawdown_per_oz=drawdown,
        exposure_seconds=math.fsum(float(r['holding_seconds']) for r in complete))


def choose(row,direction,seed=0):
    if direction=='coin':
        return 1 if hashlib.sha256(f'{seed}:{row["origin_id"]}'.encode()).digest()[0]%2 else -1
    return {'policy':int(row['side']),'reverse':-int(row['side']),'long':1,'short':-1}[direction]


def ordinal(value):return -1 if value is None else int(value)


def independent_account(decisions,lookup,direction,cooldown_seconds,quantity_oz,seed=0):
    """Compare each offered clock with the last accepted order's known interval."""
    ordered=sorted((r for r in decisions if r['status']=='SIGNAL'),
                   key=lambda r:(int(r['decision_ns']),ordinal(r.get('decision_ordinal')),r['origin_id']))
    last=None;records=[];gates=[]
    for decision in ordered:
        now=int(decision['decision_ns']);clock=(now,ordinal(decision.get('decision_ordinal')))
        gate='ACCEPTED'
        if last is not None:
            if last['status']=='CENSORED':
                detected=last.get('censor_ns')
                gate=('HALTED_UNKNOWN' if detected is not None and
                      (int(detected),ordinal(last.get('censor_source_ordinal')))<=clock else 'BUSY')
            elif (int(last['settled_ns']),ordinal(last.get('exit_source_ordinal')))>clock:gate='BUSY'
            elif now<int(last['settled_ns'])+cooldown_seconds*NS:gate='COOLDOWN'
        active=last if gate in ('BUSY','HALTED_UNKNOWN') else None
        entry_known=(active is not None and active.get('entry_ns') is not None and
                     (int(active['entry_ns']),ordinal(active.get('entry_source_ordinal')))<=clock)
        gates.append(dict(origin_id=decision['origin_id'],decision_ns=now,status=gate,
            active_origin_id=None if active is None else active['origin_id'],
            active_side=None if active is None else active.get('side'),
            active_entry_ns=active.get('entry_ns') if entry_known else None,
            active_entry_price=active.get('entry_price') if entry_known else None,
            cooldown_until_ns=int(last['settled_ns'])+cooldown_seconds*NS if gate=='COOLDOWN' else None))
        if gate=='ACCEPTED':
            side=choose(decision,direction,seed)
            last={**lookup[(decision['origin_id'],side)],'origin_id':decision['origin_id'],
                  'date':decision.get('date'),'tactic':decision.get('tactic'),'policy_side':decision['side']}
            records.append(last)
    summary=independent_summary(records,quantity_oz)
    summary.update(direction=direction,seed=seed,offered=len(gates),
                   gate_counts=dict(Counter(g['status'] for g in gates)),
                   halted=any(r['status']=='CENSORED' for r in records))
    return dict(summary=summary,records=records,gates=gates)


def coin_distribution(summaries):
    values=[s['total_net_per_oz'] for s in summaries]
    if any(x is None for x in values):return dict(complete=False,seeds=len(values),quantiles=None)
    return dict(complete=True,seeds=len(values),quantiles={str(p):float(np.quantile(values,p)) for p in (.05,.5,.95)})


def select_prefix_checks(rows):
    chosen=[]
    for label in ('QUALIFICATION_FAILED','SIGNAL','FAST_PASS_WITHOUT_ACCEPTANCE','WATCH_EXPIRED'):
        pool=[r for r in rows if r['status']=='SIGNAL'] if label=='SIGNAL' else [r for r in rows if r['reason']==label]
        if pool:chosen.append((label,min(pool,key=lambda r:hashlib.sha256(r['origin_id'].encode()).hexdigest())))
    return chosen


def restore_indices(decision,offset):
    decision=deepcopy(decision);decision['decision_index']+=offset
    for event in decision['trace']:event['index']+=offset
    return decision


def verify(data,out):
    data=Path(data);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    manifest=read(data/'manifest.json');protocol=read(data/'protocol.json');cfg=protocol['config']
    require(manifest['status']=='COMPLETE_MECHANICAL_AUDIT','Unexpected study status')
    config_path=Path(__file__).with_name('config.json')
    require(digest(config_path)==manifest['config_sha256']==protocol['config_sha256'],'Frozen config identity mismatch')
    require(read(config_path)==cfg,'Config contents differ')
    normalized={}
    for name,expected in manifest['artifacts'].items():
        path=data/name;require(path.resolve().is_relative_to(data.resolve()),'Artifact outside study')
        require(path.is_file() and digest(path)==expected,'Artifact identity mismatch: '+name)
        key=name.replace('\\','/');require(key not in normalized or normalized[key]==expected,'Conflicting artifact path')
        normalized[key]=expected
    actual={p.relative_to(data).as_posix() for p in data.rglob('*') if p.is_file() and p.name!='manifest.json'}
    require(set(normalized)==actual,'Unmanifested or missing study artifacts')
    for name,expected in manifest['code_sha256'].items():
        require(digest(ROOT/name)==expected,'Study-producing code changed: '+name)
    decisions=read(data/'decisions.json');loose=read(data/'without_place_quality_decisions.json')
    require(len({d['origin_id'] for d in decisions})==len(decisions),'Duplicate decisions')
    by_id={d['origin_id']:d for d in decisions};loose_by_id={d['origin_id']:d for d in loose}
    require(set(by_id)==set(loose_by_id),'Quality ablation changed contact cohort')
    summary=read(data/'summary.json');accounts=read(data/'accounts.json')
    signals=[d for d in decisions if d['status']=='SIGNAL']
    counts=dict(contacts=len(decisions),qualified=sum(d['qualified'] for d in decisions),signals=len(signals),
        status=dict(Counter(d['status'] for d in decisions)),reasons=dict(Counter(d['reason'] for d in decisions)),
        tactics=dict(Counter(d['tactic'] for d in signals)))
    assert_values(counts,summary['counts'],'counts')
    src=ROOT/cfg['source_study'];allpast={};prefix_checks=[];poison_checks=[];native_checks=[];zero_checks=0
    replay_count=loose_replay_count=0;rng=np.random.default_rng(20261107)
    for source in manifest['sources']:
        date=source['date'];qpath=Path(source['source']);obs_path=src/'days'/date/'observations.parquet'
        base_receipt=read(src/'days'/date/'receipt.json')
        require(digest(qpath)==source['source_sha256']==base_receipt['source_sha256'],'Native source drift')
        require(digest(qpath.parent/'manifest.json')==base_receipt['source_manifest_sha256'],'Source manifest drift')
        require(digest(obs_path)==source['observations_sha256']==base_receipt['artifacts']['observations.parquet'],
                'Source contact X drift')
        require(source['coverage_end_ns']==base_receipt['coverage_end_ns']-1,'Coverage conversion drift')
        q=pd.read_parquet(qpath,columns=['available_ns','source_ordinal','bid_nano','ask_nano','valid','epoch'])
        a=quote_arrays(q);past=pd.read_parquet(obs_path).to_dict('records')
        require(len(q)==source['quotes'] and len(past)==source['contacts'],'Source count mismatch')
        cutoff=int(pd.Timestamp(date+'T'+cfg['session']['last_signal_utc']+':00Z').value)
        day_rows=[]
        for row in past:
            oid=row['origin_id'];allpast[oid]=row;expected=by_id[oid];day_rows.append(expected)
            got=evaluate_contact(a,row,source['coverage_end_ns'],cfg['policy'],cutoff);got['date']=date
            require(got==expected,'Full native policy decision changed: '+oid);replay_count+=1
            loose_got=evaluate_contact(a,row,source['coverage_end_ns'],summary['ablation']['parameters'],cutoff)
            loose_got['date']=date;require(loose_got==loose_by_id[oid],'Quality ablation decision drift');loose_replay_count+=1
            oi=int(row['origin_index']);at_origin={k:v[:oi+1] for k,v in a.items()}
            initial=evaluate_contact(at_origin,row,int(row['t_ns']),cfg['policy'],cutoff)
            require(initial['status']!='SIGNAL' and initial['tactic'] is None and initial['side']==0,
                    'Origin reveals a later signal')
            if initial['qualified'] and int(row['t_ns'])<cutoff:
                require(initial['status']=='WATCH' and not initial['observed'],'Qualified origin is prematurely resolved')
            require(all(e['index']<=oi and e['t_ns']<=row['t_ns'] for e in initial['trace']),'Origin trace leaks future')
            zero_checks+=1
        for label,expected in select_prefix_checks(day_rows):
            row=allpast[expected['origin_id']];di=int(expected['decision_index'])
            prefix={k:v[:di+1] for k,v in a.items()}
            got=evaluate_contact(prefix,row,int(expected['decision_ns']),cfg['policy'],cutoff);got['date']=date
            require(got==expected,'Exact decision publication/timer prefix mismatch: '+expected['origin_id'])
            prefix_checks.append(dict(date=date,case=label,origin_id=expected['origin_id'],
                decision_index=di,decision_ns=expected['decision_ns'],decision_ordinal=expected['decision_ordinal'],
                timer_decision=expected['decision_ns']!=int(a['available_ns'][di]),all_fields_equal=True))
        day_signals=[d for d in day_rows if d['status']=='SIGNAL']
        pick=sorted(rng.choice(len(day_signals),size=min(10,len(day_signals)),replace=False).tolist())
        for position in pick:
            expected=day_signals[position];row=allpast[expected['origin_id']];oi=int(row['origin_index'])
            stop=int(np.searchsorted(a['available_ns'],expected['watch_deadline_ns'],side='right'))
            local={k:v[oi:stop].copy() for k,v in a.items()};after=int(expected['decision_index'])-oi+1
            count=len(local['available_ns'])-after
            require(count>0,'Selected signal has no suffix for poisoning')
            local['bid_nano'][after:]=rng.integers(1,100_000,size=count,dtype=np.int64)*100_000_000
            local['ask_nano'][after:]=local['bid_nano'][after:]+100_000_000
            local['valid'][after:]=rng.random(count)>.35
            local['epoch'][after:]+=rng.integers(0,3,size=count,dtype=np.int64)
            localpast={**row,'origin_index':0}
            got=restore_indices(evaluate_contact(local,localpast,source['coverage_end_ns'],cfg['policy'],cutoff),oi)
            got['date']=date;require(got==expected,'Signal changed after random future poisoning')
            poison_checks.append(dict(date=date,origin_id=expected['origin_id'],suffix_rows=count,all_fields_equal=True))
        native_checks.append(dict(date=date,quotes=len(q),contacts=len(past),source_sha256=source['source_sha256']))
        print(json.dumps(dict(date=date,phase='NATIVE_POLICY_PREFIX_POISON_VERIFIED',contacts=len(past))),flush=True)
    require(set(allpast)==set(by_id),'Decision cohort differs from source contacts')
    cooldown=cfg['portfolio']['cooldown_seconds'];quantity=cfg['execution']['quantity_oz']
    financial=[];coin_receipts={};paired_lookups={}
    for mode in ('bid','bbo'):
        paired=read(data/f'{mode}_paired.json');lookup={(r['origin_id'],r['side']):r for r in paired}
        require(len(lookup)==len(paired)==2*len(signals),'Paired trial identities differ')
        require(set(lookup)=={(s['origin_id'],side) for s in signals for side in (-1,1)},'Paired trial cohort changed')
        paired_lookups[mode]=lookup
        for row in paired:
            signal=by_id[row['origin_id']]
            require(row['decision_ns']==signal['decision_ns'] and row['decision_index']==signal['decision_index'],
                    'Trial is not at its recorded signal')
        for direction in ('policy','reverse','long','short'):
            trial=independent_summary([lookup[(s['origin_id'],choose(s,direction))] for s in signals],quantity)
            assert_values(trial,summary['metrics'][mode]['independent_common_signals'][direction],mode+'.trials.'+direction)
            oracle=independent_account(signals,lookup,direction,cooldown,quantity)
            saved=accounts[mode][direction]
            assert_values(oracle,saved,mode+'.account.'+direction)
        for name,account in accounts[mode].items():
            totals=independent_summary(account['records'],quantity)
            assert_values(totals,account['summary'],mode+'.totals.'+name)
            assert_values(account['summary'],summary['metrics'][mode]['sequential'][name],mode+'.published.'+name)
            require([r['origin_id'] for r in account['records']]==
                    [g['origin_id'] for g in account['gates'] if g['status']=='ACCEPTED'],'Accepted order ledger mismatch')
            assert_values(dict(Counter(g['status'] for g in account['gates'])),account['summary']['gate_counts'],'gate counts')
            require(account['summary']['halted']==bool(totals['censored']),'Unknown account must halt')
            financial.append(dict(mode=mode,account=name,orders=totals['orders'],complete=totals['complete'],
                censored=totals['censored'],total_net_per_oz=totals['total_net_per_oz'],
                realized_net_per_oz=totals['realized_net_per_oz']))
        coin_accounts=[];coin_trials=[]
        for seed in range(cfg['random_seeds']):
            coin_accounts.append(independent_account(signals,lookup,'coin',cooldown,quantity,seed)['summary'])
            coin_trials.append(independent_summary([lookup[(s['origin_id'],choose(s,'coin',seed))] for s in signals],quantity))
        assert_values(coin_accounts,read(data/f'{mode}_coin_accounts.json'),mode+'.coin accounts')
        assert_values(coin_trials,read(data/f'{mode}_coin_trials.json'),mode+'.coin trials')
        account_dist=coin_distribution(coin_accounts);trial_dist=coin_distribution(coin_trials)
        assert_values(account_dist,summary['metrics'][mode]['coins_sequential'],'coin account quantiles')
        assert_values(trial_dist,summary['metrics'][mode]['coins_common_signals'],'coin trial quantiles')
        coin_receipts[mode]=dict(sequential=account_dist,common_signals=trial_dist,
            censored_sequential_seeds=sum(not x['fully_observed'] for x in coin_accounts),
            censored_common_signal_seeds=sum(not x['fully_observed'] for x in coin_trials))
    gates={g['origin_id']:g['status'] for g in accounts['bid']['policy']['gates']}
    projected=[{k:d[k] for k in ('origin_id','reason','tactic')} for d in decisions]
    selected=pick_scenes(projected,gates,cfg['scene_count'])
    require(selected==read(data/'scene_selection.json')['origin_ids'],'Scene selection depends on extra/outcome fields')
    catalog=read(data/'catalog.json');require(len(catalog['scenes'])==len(selected),'Scene count mismatch')
    scenes=[]
    for number,entry in enumerate(catalog['scenes']):
        packet=read(data/'scenes'/f'{entry["id"]}.json');oid=packet['past']['origin_id']
        require(oid==selected[number] and packet['machine']==by_id[oid],'Scene decision identity mismatch')
        offset=int(packet['source_offset']);restored={**packet['past'],'origin_index':packet['past']['origin_index']+offset}
        require(restored==allpast[oid],'Scene changed past')
        tape=pd.read_parquet(data/'scenes'/f'{entry["id"]}.parquet');oi=packet['past']['origin_index']
        require(int(tape.available_ns.iloc[oi])==packet['past']['t_ns'] and
                int(tape.source_ordinal.iloc[oi])==packet['past']['source_ordinal'],'Scene origin publication mismatch')
        scenes.append(dict(id=entry['id'],origin_id=oid,status=by_id[oid]['status'],
            reason=by_id[oid]['reason'],tactic=by_id[oid]['tactic'],side=by_id[oid]['side'],
            bid_account_gate=packet['portfolio']['bid']))
    code_files=sorted(p for p in Path(__file__).parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
                      (p.suffix in ('.py','.js','.css','.html') or p.name=='config.json'))
    receipt=dict(status='VERIFIED_FIXED_MECHANICAL_AUDIT',verified_utc=datetime.now(timezone.utc).isoformat(),
        study=str(data.resolve()),manifest_sha256=digest(data/'manifest.json'),config_sha256=digest(config_path),
        artifact_paths_verified=len(normalized),recorded_study_code_verified=manifest['code_sha256'],
        current_runtime_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in code_files},
        source_checks=native_checks,counts=counts,full_policy_decisions_replayed=replay_count,
        quality_ablation_decisions_replayed=loose_replay_count,origin_zero_prefix_checks=zero_checks,
        exact_native_decision_prefix_checks=prefix_checks,random_future_poison_checks=poison_checks,
        independent_financial_checks=financial,independent_coin_checks=coin_receipts,scenes=scenes,
        scene_selection_check='Reproduced using reason/tactic/origin hash and causally recorded account gate; '
                              'no current-trade outcome or profit columns. This is not a random blind sample.',
        limitations=['Full policy replay uses the same policy implementation; prefix and poison checks test causality separately.',
            'Accounting uses an independent scalar oracle over saved execution results; no new exchange execution model.',
            'Censored positions remain unknown, halt accounts, and suppress full-total/coin quantile claims.',
            'Two previously researched dates; no ML, parameter search, adaptation or fresh economic admission.'])
    dump(out,receipt)
    print(json.dumps(dict(status=receipt['status'],decisions=replay_count,prefixes=len(prefix_checks),
        poisoned_signals=len(poison_checks),financial_accounts=len(financial),receipt=str(out))),flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',default='research_results/poi_trader_v1/study_v1')
    parser.add_argument('--out',default='research_results/poi_trader_v1/verification/receipt.json')
    args=parser.parse_args();verify(args.data,args.out)
