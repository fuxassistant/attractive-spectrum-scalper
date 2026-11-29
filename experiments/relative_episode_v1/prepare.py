"""Rebuild new forming-episode origins from admitted canonical GC sources."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from experiments.mechanical_lab.data import ROOT, digest
from experiments.mechanical_lab.signals import build_features
from experiments.zone_conditional_v1.mbo_features import GlobalMBOContext
from experiments.loser_walkforward_v2.prepare import clean, dump, check
from .organizer import organize, NS
from .schedule import clock_features
from .targets import quote_arrays, target_from_arrays

HERE=Path(__file__).resolve().parent


def validate_config(config):
    fixed={'transition_fraction':.25,'scale_bin_edges':[.25,.75,1.5],
           'time_bin_fractions':[.2,.6,1.],
           'loss_weights':{'joint_nll':.25,'transition_nll':1.,'depth_rps':.5,'extension_rps':.5}}
    for name,value in fixed.items():
        if config[name]!=value:raise ValueError(f'{name}: this target/loss version has a fixed contract')


def inventory(config):
    inv=json.loads((ROOT/config['inventory']).read_text())
    wanted=inv['added_dates']+inv['original_dates']
    cat=ROOT/'data/derived/full_mbo_v1'
    manifest=json.loads((cat/'manifest.json').read_text())
    admission={x['key']:x for x in json.loads((cat/'training_catalog.json').read_text())['captures']}
    sources=[]
    for date in wanted:
        matches=[c for c in manifest['captures'] if c['status']=='COMPLETE'
            and c['entry']['selection']['date']==date and admission.get(c['key'],{}).get('eligible')]
        if len(matches)!=1: raise ValueError(f'Ambiguous/inadmissible {date}')
        sources.append(matches[0])
    return sources, {'manifest':digest(cat/'manifest.json'),'admission':digest(cat/'training_catalog.json'),
                     'inventory':digest(ROOT/config['inventory'])}


def memory_fields(closes, times, origin, previous=False):
    x={}; prefix='x_memory_previous_' if previous else 'x_memory_recent_'
    if not previous:
        mask=(times<=origin['t_ns'])&(times>=origin['t_ns']-180*60*NS)
        closes=closes[mask];times=times[mask]
    width=.25*origin['amplitude']
    for name,center in [('anchor',origin['anchor2']/(2*NS)),('extreme',origin['extreme2']/(2*NS))]:
        hit=np.abs(closes-center)<=width
        x[prefix+name+'_close_fraction']=float(hit.mean()) if len(hit) else np.nan
        x[prefix+name+'_last_close_minutes']=(origin['t_ns']-int(times[hit][-1]))/(60*NS) if hit.any() else np.nan
    x[prefix+'known']=float(bool(len(closes)))
    return x


def build_origins(q,bars,seconds,config,selection_ns,date,symbol,previous_bars=None,coverage_end_ns=None):
    validate_config(config)
    f=build_features(bars)
    states={name:organize(q,f,float(scale),config) for name,scale in config['scales'].items()}
    states['context']=organize(q,f,3.0,config)
    mbo=GlobalMBOContext(seconds,q,selection_available_ns=selection_ns,
        coverage_end_ns=int(coverage_end_ns) if coverage_end_ns is not None else int(q.available_ns.iloc[-1])+1,
        window_seconds=30)
    # Prefix-only callers may use their last observed quote as the source bound.
    minute=(f.bar_end_ns.to_numpy(np.int64)//(60*NS))
    eligible=f.ready.to_numpy(bool)&(f.t_ns.to_numpy(np.int64)>=selection_ns)
    eligible&=minute%config['origin_every_minutes']==0
    valid_bars=f.bar_usable.to_numpy(bool)
    closes=f.c.to_numpy(float)[valid_bars]; close_times=f.t_ns.to_numpy(np.int64)[valid_bars]
    dayhigh=f.h.where(f.bar_usable).cummax().to_numpy(float)
    daylow=f.l.where(f.bar_usable).cummin().to_numpy(float)
    prev_closes=np.array([]);prev_times=np.array([],dtype=np.int64)
    if previous_bars is not None:
        keep=previous_bars.valid & previous_bars.coverage.ge(1-1e-9)
        prev_closes=previous_bars.c.to_numpy(float)[keep]
        prev_times=previous_bars.available_ns.to_numpy(np.int64)[keep]
    rows=[];seen=set()
    for name,st in states.items():
        if name=='context':continue
        big=states['broad' if name=='local' else 'context']
        for k in np.flatnonzero(eligible):
            r=st.iloc[k].to_dict()
            # Mixed Series converts ints to float; restore exact identity fields.
            for col in ('t_ns','anchor_ns','extreme_ns','recognized_ns','price2','anchor2','extreme2','side','episode_number','epoch','phase_index'):
                r[col]=int(st[col].iloc[k])
            if r['side'] not in (-1,1) or not np.isfinite(r['amplitude']):continue
            if not (0<=r['known_depth']<1) or r['leg_seconds']>config['max_episode_seconds']:continue
            eid=f'{date}:{name}:{r["episode_number"]}'
            key=(eid,r['phase_index'])
            if key in seen:continue
            seen.add(key)
            side=r['side'];a=r['amplitude'];t=r['t_ns'];row=f.iloc[k]
            phase='COUNTER' if r['phase_index'] else 'DRIVE'
            out={**r,'date':date,'symbol':symbol,'scale':name,'phase':phase,'episode_id':eid,
                 'origin_id':f'{eid}:{phase}','origin_price':r['price2']/(2*NS),
                 'anchor_price':r['anchor2']/(2*NS),'extreme_price':r['extreme2']/(2*NS),
                 'bar_context_ns':int(f.t_ns.iloc[k])}
            out.update(x_geo_amplitude=np.log1p(a),x_geo_atr=np.log1p(row.atr14),
                x_geo_depth=r['known_depth'],x_geo_extend_distance=.25+r['known_depth'],
                x_geo_deep_distance=.25,x_geo_scale=config['scales'][name],
                x_geo_physical_side=side,x_geo_phase=r['phase_index'],
                x_geo_spread=(float(q.ask_nano.iloc[np.searchsorted(q.available_ns.to_numpy(np.int64),t,side='right')-1])
                              -float(q.bid_nano.iloc[np.searchsorted(q.available_ns.to_numpy(np.int64),t,side='right')-1]))/(NS*a))
            for field in ('leg_seconds','extreme_age','age_since_recognition','previous_seconds'):
                out['x_path_log_'+field]=np.log1p(r[field])
            out.update(x_path_efficiency=r['efficiency'],x_path_previous_efficiency=r['previous_efficiency'],
                x_path_previous_amplitude_ratio=r['previous_amplitude']/a,
                x_path_body=side*row.body_atr,x_path_range=row.range_atr,
                x_path_upper_wick=row.upper_wick_fraction if side==1 else row.lower_wick_fraction,
                x_path_lower_wick=row.lower_wick_fraction if side==1 else row.upper_wick_fraction)
            large=big.iloc[k]
            known=(int(big.side.iloc[k]) in (-1,1) and int(big.recognized_ns.iloc[k])>=0
                   and np.isfinite(large.amplitude) and large.amplitude>0)
            out.update(x_context_large_known=float(known),
                x_context_alignment=side*int(big.side.iloc[k]) if known else np.nan,
                x_context_large_depth=float(large.known_depth) if known else np.nan,
                x_context_amplitude_ratio=a/float(large.amplitude) if known else np.nan,
                x_context_bb=side*row.bb_z,x_context_trend=side*row.trend_atr,
                x_context_stretch=side*row.stretch_atr,x_context_efficiency=row.efficiency20,
                x_context_atr_ratio=row.atr_ratio,
                x_context_day_position=(out['origin_price']-daylow[k])/max(.1,dayhigh[k]-daylow[k]))
            out.update(memory_fields(closes,close_times,r))
            out.update(memory_fields(prev_closes,prev_times,r,True))
            x,meta=mbo.window(int(t),side)
            for field in ('known','trade_total_log','event_count_log','native_quote_count_log','path_ticks_log',
                          'toward_progress_ticks','toward_path_efficiency','endpoint_age_seconds'):
                out['x_activity_'+field]=x[field]
            for field in ('trade_imbalance','trade_unknown_fraction','book_net_pressure','depth_1_toward_imbalance',
                          'depth_4_toward_imbalance','depth_12_toward_imbalance','depth_12_total_log',
                          'replenishment_fraction','matched_remove_fraction',
                          'support_replenishment_log','opposition_replenishment_log',
                          'support_unmatched_remove_log','opposition_unmatched_remove_log'):
                out['x_mbo_'+field]=x[field]
            out.update(mbo_scope=meta['source_scope'],mbo_status=meta['status'],
                mbo_available_ns=int(meta['max_source_available_ns']),mbo_window_end_ns=int(meta['window_end_ns']))
            out.update(clock_features(int(t)))
            rows.append(out)
    return pd.DataFrame(rows),f


def prepare_day(source,previous,config,destination):
    started=time.perf_counter();sel=source['entry']['selection'];date=sel['date']
    out=Path(destination)/'days'/date; receipt=out/'receipt.json'
    dependencies=('organizer.py','targets.py','prepare.py','schedule.py','loss.py',
                  '../mechanical_lab/signals.py','../zone_conditional_v1/mbo_features.py')
    code_hashes={name:digest(HERE/name) for name in dependencies}
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['implementation']!=code_hashes:raise ValueError('Prepared data implementation changed')
        if old['config_sha256']!=digest(Path(destination)/'config.json'):raise ValueError('Configuration changed')
        for p,h in old['source_hashes'].items():check(Path(p),h)
        for p,h in old['artifacts'].items():check(out/p,h)
        return old
    out.mkdir(parents=True,exist_ok=True)
    market=Path(source['market']);mm=json.loads((market/'manifest.json').read_text())
    hashes={str(market/'manifest.json'):check(market/'manifest.json',source['market_manifest_sha256'])}
    for name in ('quotes.parquet','bars.parquet','seconds.parquet'):
        hashes[str(market/name)]=check(market/name,mm['payloads'][name])
    q=pd.read_parquet(market/'quotes.parquet');bars=pd.read_parquet(market/'bars.parquet')
    seconds=pd.read_parquet(market/'seconds.parquet');coverage=int(mm['input']['end_ns'])+1
    prior=None
    if previous:
        pp=Path(previous['market']);pm=json.loads((pp/'manifest.json').read_text())
        hashes[str(pp/'manifest.json')]=check(pp/'manifest.json',previous['market_manifest_sha256'])
        hashes[str(pp/'bars.parquet')]=check(pp/'bars.parquet',pm['payloads']['bars.parquet'])
        prior=pd.read_parquet(pp/'bars.parquet')
    origins,_=build_origins(q,bars,seconds,config,int(sel['selection_available_ns']),date,sel['symbol'],prior,coverage)
    ys=[];arrays=quote_arrays(q)
    for r in origins.to_dict('records'):
        for h in config['horizons_seconds']:
            ys.append({'origin_id':r['origin_id'],'episode_id':r['episode_id'],'date':date,
                       **target_from_arrays(arrays,r,h,coverage,config['max_quote_gap_seconds'])})
    targets=pd.DataFrame(ys)
    origins.to_parquet(out/'origins.parquet',index=False);targets.to_parquet(out/'targets.parquet',index=False)
    rec=dict(date=date,symbol=sel['symbol'],source=str(market),coverage_end_ns=coverage,
        selection_ns=int(sel['selection_available_ns']),quote_rows=len(q),origins=len(origins),
        target_rows=len(targets),known_targets=int(targets.known.sum()),
        phases=origins.groupby(['scale','phase']).size().to_dict(),
        mbo_status=origins.mbo_status.value_counts().to_dict(),source_hashes=hashes,
        implementation=code_hashes,config_sha256=digest(Path(destination)/'config.json'),
        artifacts={p.name:digest(p) for p in out.glob('*.parquet')},elapsed_seconds=time.perf_counter()-started)
    dump(receipt,rec);return rec


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--dates',nargs='*');args=ap.parse_args();out=ROOT/args.out
    config=json.loads((HERE/'config.json').read_text());out.mkdir(parents=True,exist_ok=True)
    validate_config(config)
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:raise ValueError('Frozen config differs')
    dump(out/'config.json',config);sources,cat_hashes=inventory(config)
    jobs=[]
    for k,s in enumerate(sources):
        date=s['entry']['selection']['date'];prev=sources[k-1] if k else None
        if prev and (prev['entry']['selection']['symbol']!=s['entry']['selection']['symbol']
            or (pd.Timestamp(date)-pd.Timestamp(prev['entry']['selection']['date'])).days>4):prev=None
        if not args.dates or date in args.dates:jobs.append((s,prev,config,str(out)))
    dump(out/'inventory.json',{'catalog_hashes':cat_hashes,'dates':[s['entry']['selection']['date'] for s in sources],
        'source_scope':'Same 47 previously inspected days; new origins, no old outcomes or flags reused.'})
    receipts=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(prepare_day,*j) for j in jobs]
        for fu in as_completed(fs):
            r=fu.result();receipts.append(r);print(json.dumps({k:r[k] for k in ('date','origins','known_targets','elapsed_seconds')}),flush=True)
    receipts.sort(key=lambda r:r['date'])
    for name in ('origins','targets'):
        pd.concat([pd.read_parquet(out/'days'/r['date']/(name+'.parquet')) for r in receipts],ignore_index=True).to_parquet(out/(name+'.parquet'),index=False)
    dump(out/'manifest.json',{'status':'PREPARED_EXPLORATORY','days':len(receipts),'receipts':receipts,
        'catalog_hashes':cat_hashes,'artifacts':{p.name:digest(p) for p in out.glob('*.parquet')}})


if __name__=='__main__':main()
