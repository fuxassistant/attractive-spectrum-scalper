"""Rebuild BID visits, audit first retest availability, then scan private future."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest, source_for
from experiments.zone_episode_lab.episodes import build_episodes, NS

HERE = Path(__file__).resolve().parent


def safe(v):
    if isinstance(v, dict): return {str(k): safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [safe(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    return v


def dump(path, v):
    Path(path).write_text(json.dumps(safe(v), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def arrays(q):
    return {c: q[c].to_numpy() for c in ('available_ns','bid_nano','ask_nano','valid','epoch','source_ordinal')}


def support_segments(q, max_age_ns=30*NS):
    a=arrays(q); t=a['available_ns']
    good=a['valid'] & (a['bid_nano']>0) & (a['ask_nano']>a['bid_nano']) & (a['epoch']>=0)
    breaks=np.r_[True, (~good[1:]) | (~good[:-1]) | (np.diff(t)>=max_age_ns) | (np.diff(a['epoch'])!=0)]
    return np.cumsum(breaks), good


def admit_contacts(q, events, episodes, *, date, selection_ns, config):
    """Only arrival fields and already completed prior visits may enter X.

    No current episode's end, outcome, duration or future dwell is read here.
    Source ordinal/index resolve equal publication timestamps.
    """
    a=arrays(q); t=a['available_ns']; p=a['bid_nano']
    if np.any(np.diff(t)<0) or np.any((np.diff(t)==0)&(np.diff(a['source_ordinal'])<=0)):
        raise ValueError('Native publication order must be total and stable')
    seg,good=support_segments(q,int(config['max_quote_age_seconds']*NS))
    path=np.r_[0,np.cumsum(np.abs(np.diff(p)))]
    width=int(config['bin_ticks'])*100_000_000; pad=int(config['departure_ticks'])*100_000_000
    day=int(pd.Timestamp(date,tz='UTC').value)
    def clock_ns(value):
        hour,minute=map(int,value.split(':'))
        if not (0<=hour<24 and 0<=minute<60):raise ValueError('Invalid UTC decision clock')
        return day+(hour*3600+minute*60)*NS
    start=clock_ns(config.get('decision_start_utc','07:00'));end=clock_ns(config.get('decision_end_utc','20:30'))
    if end<=start:raise ValueError('This diagnostic requires a within-date decision window')
    # This table contains terminal rows, but only prior ends < the query are used.
    completed=episodes.loc[episodes.outcome_code.isin([1,2,3,4])]
    prior={(int(r.zone_low_nano),int(r.end_ns)):r for r in completed.itertuples()}
    by_zone={int(k):g.sort_values('end_ns') for k,g in completed.groupby('zone_low_nano')}
    arrivals=events.loc[events.event_type.isin(['ARRIVAL','PRESENT_ON_RESTART'])]
    index_by_episode={int(r.episode_id):r for r in episodes.itertuples()}
    rows=[]; observations=[]
    for e in arrivals.itertuples():
        r=index_by_episode[int(e.episode_id)]; ix=int(r.arrival_index); origin=int(e.available_ns)
        low=int(e.zone_low_nano); high=low+width; dep=int(r.previous_departure_ns)
        oid=f'{date}:{int(a["epoch"][ix])}:{low}:{origin}:{int(a["source_ordinal"][ix])}'
        reason='ADMITTED'; previous=prior.get((low,dep)); approach_ix=-1
        if e.event_type!='ARRIVAL' or int(e.side)==0: reason='UNKNOWN_APPROACH'
        elif not (max(start,int(selection_ns))<=origin<end): reason='OUTSIDE_DECISION_CLOCK'
        elif previous is None: reason='NO_COMPLETED_KNOWN_PRIOR_VISIT'
        elif not good[ix] or not (low<=int(p[ix])<high): reason='NO_SUPPORTED_BID_CONTACT'
        elif seg[int(previous.arrival_index)]!=seg[ix]: reason='PRIOR_SUPPORT_BREAK'
        else:
            begin=int(np.searchsorted(t,dep,side='left'))
            # First return into the outer approach band after the confirmed departure.
            near=np.flatnonzero((p[begin:ix+1]>low-pad)&(p[begin:ix+1]<high+pad))
            if len(near): approach_ix=begin+int(near[0])
            if approach_ix<0: reason='NO_OBSERVED_APPROACH'
            elif max(int(previous.arrival_ns),int(selection_ns))>=int(t[approach_ix]): reason='POI_NOT_AVAILABLE_BEFORE_APPROACH'
            elif dep>=int(t[approach_ix]): reason='NO_SEPARATED_APPROACH'
        audit=dict(origin_id=oid,date=date,t_ns=origin,source_ordinal=int(a['source_ordinal'][ix]),
                   origin_index=ix,episode_id=int(e.episode_id),zone_low_nano=low,
                   admitted=reason=='ADMITTED',reason=reason)
        rows.append(audit)
        if reason!='ADMITTED': continue
        history=by_zone[low]
        history=history.loc[(history.end_ns<origin)&history.arrival_index.map(lambda z:seg[int(z)]==seg[ix])]
        # The area becomes usable when both its first known visit and route selection are available.
        birth=max(int(history.arrival_ns.min()),int(selection_ns))
        prev_visits=[dict(start_ns=int(z.arrival_ns),end_ns=int(z.end_ns),dwell_seconds=float(z.core_dwell_seconds),
                         outcome=str(z.outcome)) for z in history.tail(3).itertuples()]
        observation={**audit,'zone_high_nano':high,'approach_side':-int(e.side),
            'poi_id':f'{date}:{int(a["epoch"][ix])}:{int(seg[ix])}:{low}','poi_available_ns':birth,
            'support_segment_id':int(seg[ix]),
            'approach_start_ns':int(t[approach_ix]),'origin_bid_nano':int(p[ix]),
            'epoch':int(a['epoch'][ix]),'previous_arrival_ns':int(previous.arrival_ns),
            'previous_departure_ns':dep,'previous_departure_price_nano':int(previous.end_price_nano),
            'previous_dwell_seconds':float(previous.core_dwell_seconds),
            'previous_duration_seconds':float(previous.duration_seconds),
            'prior_visits':len(history),'absence_seconds':(origin-dep)/NS,
            'approach_seconds':(origin-int(t[approach_ix]))/NS,
            'approach_path_per_oz':float(path[ix]-path[int(r.previous_departure_index)])/NS,
            'position_in_zone':(int(p[ix])-low)/width,
            'spread_per_oz':int(a['ask_nano'][ix]-p[ix])/NS,
            'prior_visits_json':json.dumps(prev_visits,ensure_ascii=False,separators=(',',':'))}
        observations.append(observation)
    return pd.DataFrame(rows),pd.DataFrame(observations)


def select_scenes(obs, count):
    """Frozen X-only selection. No target column is accepted or inspected."""
    selected=[]
    for side in (-1,1):
        pool=obs.loc[obs.approach_side.eq(side)].copy()
        pool['selection_hash']=pool.origin_id.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
        selected.extend(pool.sort_values('selection_hash').head(count//2).origin_id)
    return selected


def target_config(cfg):
    from .targets import TargetConfig
    return TargetConfig(horizon_seconds=cfg['horizon_seconds'],width_ticks=cfg['bin_ticks'],
        far_distance_ticks=cfg['far_ticks'],far_confirmation_seconds=cfg['far_confirmation_seconds'],
        accept_inside_seconds=cfg['accept_seconds'],max_quote_age_seconds=cfg['max_quote_age_seconds'],
        residual_distance_ticks=cfg['residual_ticks'])


def prepare(out):
    from .targets import evaluate_retest
    cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8'))
    tc=target_config(cfg)
    training_path=ROOT/'data/derived/full_mbo_v1/training_catalog.json'
    training=json.loads(training_path.read_text())
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'days').mkdir();(out/'scenes').mkdir()
    dump(out/'protocol.json',dict(config=cfg,config_sha256=digest(HERE/'config.json'),
         stage='ADMISSION_AND_SEMANTIC_AUDIT_NO_TRAINING',prices='native BID',training_catalog_sha256=digest(training_path),
         admission_scope='Capture eligibility + native BID support, route selection and declared UTC clocks. Prior feature entry_allowed masks are not used; this is not certification of the existing feature-training admission.',
         approach_definition='First observed entrance into outer approach band after last confirmed departure; may include aborted approaches before contact.',
         scene_selection='Frozen by orientation and hash before target scan',
         source_scope='2 previously researched consecutive UTC files. No fresh holdout. No current/previous-day adaptation.'))
    combined=[]; receipts=[]; catalog=[]
    for date in cfg['dates']:
        begin=time.perf_counter(); dest=out/'days'/date;dest.mkdir()
        source=source_for(date,cfg['route']);market=Path(source['market'])
        if not market.is_absolute():market=ROOT/market
        key=market.relative_to(ROOT/'data/derived/full_mbo_v1/market').as_posix()
        eligibility=[r for r in training['captures'] if r['key']==key]
        if len(eligibility)!=1 or not eligibility[0]['eligible']:raise ValueError('Source excluded by training admission')
        manifest=json.loads((market/'manifest.json').read_text())
        if manifest['status']!='COMPLETE' or digest(market/'manifest.json')!=source['market_manifest_sha256']:
            raise ValueError('Source manifest mismatch')
        qpath=market/'quotes.parquet'
        if digest(qpath)!=manifest['payloads']['quotes.parquet']:raise ValueError('Native payload mismatch')
        q=pd.read_parquet(qpath,columns=['available_ns','bid_nano','ask_nano','valid','epoch','source_ordinal'])
        coverage=int(manifest['input']['end_ns'])+1
        selection=int(source['entry']['selection']['selection_available_ns'])
        ev,ep=build_episodes(q,end_ns=coverage,price_basis='bid',bin_ticks=cfg['bin_ticks'],
             departure_ticks=cfg['departure_ticks'],symmetric_departure=cfg['symmetric_departure'],confirmation_seconds=cfg['confirmation_seconds'],
             max_quote_age_seconds=cfg['max_quote_age_seconds'])
        ev.to_parquet(dest/'events.parquet',index=False);ep.to_parquet(dest/'episodes.parquet',index=False)
        audit,obs=admit_contacts(q,ev,ep,date=date,selection_ns=selection,config=cfg)
        audit.to_parquet(dest/'admission.parquet',index=False);obs.to_parquet(dest/'observations.parquet',index=False)
        identities=select_scenes(obs,cfg['scene_count_per_day']);dump(dest/'scene_selection.json',identities)
        print(json.dumps(dict(date=date,phase='X_FROZEN',quotes=len(q),origins=len(obs),scenes=len(identities))),flush=True)
        aa=arrays(q); targets=[]
        for n,row in enumerate(obs.to_dict('records')):
            target=evaluate_retest(aa,int(row['origin_index']),int(row['zone_low_nano']),int(row['zone_high_nano']),
                                  int(row['approach_side']),coverage,tc)
            target['origin_id']=row['origin_id'];targets.append(target)
            if row['origin_id'] in identities:
                sid=f'poi_{date}_{identities.index(row["origin_id"])+1:02d}'
                t0=int(row['t_ns']); a=max(0,int(np.searchsorted(aa['available_ns'],min(t0-cfg['scene_history_seconds']*NS,int(row['previous_arrival_ns'])),'left'))-1)
                b=int(np.searchsorted(aa['available_ns'],t0+cfg['horizon_seconds']*NS,'right'))
                tape=q.iloc[a:b].copy();tape.to_parquet(out/'scenes'/f'{sid}.parquet',index=False)
                packet=dict(past=row,target=target,origin_local_index=int(row['origin_index'])-a,
                    coverage_end_ns=coverage,selection='X_ONLY: approach side and SHA256 of immutable origin',source=str(qpath),synthetic=False)
                dump(out/'scenes'/f'{sid}.json',packet)
                catalog.append(dict(id=sid,title=f'{date} · {pd.Timestamp(t0,unit="ns",tz="UTC").strftime("%H:%M:%S")} UTC',
                                    subtitle='Подход снизу' if row['approach_side']==-1 else 'Подход сверху',synthetic=False))
            if n and n%1000==0:print(json.dumps(dict(date=date,targets=n)),flush=True)
        dump(dest/'targets.json',targets)
        labels=pd.Series([x['first_training_label'] for x in targets]).value_counts().to_dict()
        receipt=dict(date=date,quotes=len(q),origins=len(obs),admission=audit.reason.value_counts().to_dict(),
            target_counts=labels,jump_over=int(ev.event_type.eq('JUMP_OVER').sum()),
            source=str(qpath),source_sha256=manifest['payloads']['quotes.parquet'],
            source_manifest_sha256=source['market_manifest_sha256'],selection_available_ns=selection,
            coverage_end_ns=coverage,elapsed_seconds=time.perf_counter()-begin,
            artifacts={p.name:digest(p) for p in dest.iterdir() if p.is_file()})
        dump(dest/'receipt.json',receipt);receipts.append(receipt);combined.append(obs)
        print(json.dumps(safe(receipt)),flush=True)
    pd.concat(combined,ignore_index=True).to_parquet(out/'observations.parquet',index=False)
    dump(out/'catalog.json',dict(scenes=catalog,protocol=cfg))
    dump(out/'manifest.json',dict(status='PREPARED_NO_MODEL',receipts=receipts,
        artifacts={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    prepare(parser.parse_args().out)
