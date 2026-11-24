"""Fixed risk variants over a corrected, shared MID admission schedule."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from experiments.scenario_lab_v1.tape import ROOT, captures, load_day
from experiments.scenario_lab_v1.manager import run_manager,ManagerConfig
from spectrum.market.calendar import MarketCalendar
from .model import contextualize,make_episodes,score_entries,NS

HERE=Path(__file__).parent
POLICIES=['unit','cap2','tail20','context20','hot2','previous_session','hot2_flow','hot2_daylag','hot2_gate']
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=float),encoding='utf-8')


def add_flow(frame,source_captures,cfg):
    d=frame.copy();d['flow']=-2;d['flow_value']=np.nan
    d['flow_available_ns']=-1;d['flow_volume']=np.nan
    for date,part in d.groupby('date'):
        path=Path(source_captures[date][0]['market'])/'seconds.parquet'
        s=pq.read_table(path,columns=['available_ns','epoch','valid','book_valid','age_ns',
            'c_trade_buy','c_trade_sell']).to_pandas()
        av=s.available_ns.to_numpy(np.int64)
        now=part.entry_ns.to_numpy(np.int64)
        before=now-int(cfg['flow_lookback_seconds']*NS)
        i=np.searchsorted(av,now,'right')-1;j=np.searchsorted(av,before,'right')-1
        ic=np.maximum(i,0);jc=np.maximum(j,0)
        good=s.valid.to_numpy(bool)&s.book_valid.to_numpy(bool)&s.age_ns.between(0,30*NS).to_numpy()
        ep=s.epoch.to_numpy()
        ok=(i>=0)&(j>=0)&good[ic]&good[jc]&(ep[ic]==ep[jc])
        ok&=(now-av[ic]<=30*NS)&(before-av[jc]<=30*NS)
        buy=s.c_trade_buy.to_numpy()[ic]-s.c_trade_buy.to_numpy()[jc]
        sell=s.c_trade_sell.to_numpy()[ic]-s.c_trade_sell.to_numpy()[jc]
        vol=buy+sell;ok&=(buy>=0)&(sell>=0)&(vol>0)
        value=np.where(ok,part.side.to_numpy()*(buy-sell)/np.maximum(vol,1),np.nan)
        flow=np.select([value>=cfg['flow_threshold'],value<=-cfg['flow_threshold']],[1,-1],default=0)
        d.loc[part.index,'flow']=np.where(ok,flow,-2)
        d.loc[part.index,'flow_value']=value
        d.loc[part.index,'flow_available_ns']=np.where(ok,av[ic],-1)
        d.loc[part.index,'flow_volume']=np.where(ok,vol,np.nan)
    assert (d.flow_available_ns<=d.entry_ns).all()
    return d


def metrics(d,q,dates,mask=None):
    if mask is None:mask=np.ones(len(d),bool)
    f=d.loc[mask];size=np.asarray(q)[mask];p=f.net.to_numpy();y=p*size
    daily=pd.Series(y,index=f.date).groupby(level=0).sum().reindex(dates,fill_value=0.)
    curve=np.r_[0,np.cumsum(y)];dd=np.maximum.accumulate(curve)-curve
    gains=np.maximum(p,0).sum();losses=-np.minimum(p,0).sum()
    g=np.maximum(y,0).sum();l=-np.minimum(y,0).sum()
    k=max(1,int(np.ceil(len(daily)*.05)))
    return dict(trades=int((size>0).sum()),opportunities=len(f),net=float(y.sum()),mean_size=float(size.mean()),
        gains=float(g),losses=float(l),positive_retention=float(g/gains) if gains else 0.,
        negative_retention=float(l/losses) if losses else 0.,
        realized_drawdown=float(dd.max(initial=0)),worst_day=float(daily.min()),
        expected_shortfall_5pct_days=float(-daily.nsmallest(k).mean()),
        daily=daily.to_dict())


def assess(d,cfg,out,label,evaluation_dates=None):
    dates=sorted(d.date.unique()) if evaluation_dates is None else evaluation_dates
    base=np.minimum(1.,cfg['initial_risk_budget']/np.maximum(d.risk,cfg['risk_floor']))
    quantities={'unit':np.ones(len(d)),'cap2':base.to_numpy()}
    for name in POLICIES[2:-1]:quantities[name]=base.to_numpy()*d[name].to_numpy()
    quantities['hot2_gate']=base.to_numpy()*np.where(d.hot2.to_numpy()==.25,0.,1.)
    for name,q in quantities.items():d['size_'+name]=q
    result={}
    for period,mask in [('all',np.ones(len(d),bool)),('H1',(d.date<cfg['evaluation_start']).to_numpy()),
                        ('H2',(d.date>=cfg['evaluation_start']).to_numpy())]:
        used_dates=[x for x in dates if (period=='all' or (x<cfg['evaluation_start'])==(period=='H1'))]
        result[period]={name:metrics(d,q,used_dates,mask) for name,q in quantities.items()}
        # A constant with the same mean size is a descriptive exposure control.
        for name,q in quantities.items():
            if name in ['unit','cap2']:continue
            result[period][name]['same_mean_constant']=metrics(d,np.full(len(d),q[mask].mean()),used_dates,mask)
            c=result[period]['cap2'];z=result[period][name]
            z['gain_vs_cap']=z['gains']/c['gains'] if c['gains'] else 0
            z['loss_vs_cap']=z['losses']/c['losses'] if c['losses'] else 0
    d.to_parquet(out/(label+'_entries.parquet'),index=False)
    return result,d


def random_controls(d,cfg,evaluation_dates=None):
    """Retrospective matched permutations; not deployable policies or p-values."""
    rng=np.random.default_rng(cfg['random_seed'])
    d=d[d.date>=cfg['evaluation_start']].copy().reset_index(drop=True)
    groups=list(d.groupby([d.date.str[:7],d['scale'],d.session],sort=False).indices.values())
    dates=sorted(d.date.unique()) if evaluation_dates is None else [x for x in evaluation_dates if x>=cfg['evaluation_start']]
    base=d.size_cap2.to_numpy();results={}
    for name in ['context20','hot2','previous_session','hot2_flow','hot2_gate']:
        multipliers=(d['size_'+name]/d.size_cap2).to_numpy();runs=[]
        for _ in range(cfg['random_controls']):
            perm=multipliers.copy()
            for ix in groups:perm[ix]=rng.permutation(perm[ix])
            m=metrics(d,base*perm,dates)
            runs.append({k:m[k] for k in ['net','gains','losses','realized_drawdown','mean_size']})
        z=pd.DataFrame(runs);actual=metrics(d,d['size_'+name],dates)
        results[name]=dict(actual={k:actual[k] for k in z.columns},
            random_median=z.median().to_dict(),random_p05=z.quantile(.05).to_dict(),random_p95=z.quantile(.95).to_dict(),
            fraction_random_net_at_least_actual=float(z.net.ge(actual['net']).mean()),
            label='Exploratory matched-permutation ranking, no multiple-testing or selection correction')
    return results


def run(out):
    cfg=read(HERE/'config.json');parent=read(ROOT/cfg['source_run']/'protocol.json')['config']
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    files=sorted((ROOT/cfg['source_run']).glob('*_shadow.parquet'))
    sources={p.stem.replace('_shadow',''):p for p in files}
    catalog=read(ROOT/'data/derived/full_mbo_v1/training_catalog.json')
    allowed={r['date'] for r in catalog['captures'] if r['eligible']}
    protocol=dict(config=cfg,parent_config=parent,code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        manager_sha256=sha(ROOT/'experiments/scenario_lab_v1/manager.py'),
        input_sha256={str(p):sha(p) for p in sources.values()},
        training_catalog_sha256=sha(ROOT/'data/derived/full_mbo_v1/training_catalog.json'),
        policies=POLICIES,created_before_run=True)
    dump(out/'protocol.json',protocol)
    frames={name:pd.read_parquet(p) for name,p in sources.items()}
    original_dates=sorted(frames['real'].date.unique())
    latency=int(parent['latency_ms']*1e6)
    gap_dates=sorted(set().union(*[set(d.loc[d.reason.eq('GAP'),'date']) for d in frames.values()]))
    last_supported={};cal=MarketCalendar()
    for date in gap_dates:
        tape=load_day(date,parent,cal)
        last_supported[date]=int(np.flatnonzero(tape.ok)[-1])
    incomplete_dates=set()
    for d in frames.values():
        for date,last in last_supported.items():
            if ((d.date==date)&d.reason.eq('GAP')&d.exit_s.eq(last)).any():incomplete_dates.add(date)
    dates=sorted((set(original_dates)&allowed)-incomplete_dates)
    dump(out/'admission.json',dict(original_days=len(original_dates),admitted_days=len(dates),
        excluded_by_catalog=sorted(set(original_dates)-allowed),
        excluded_incomplete_end=sorted(incomplete_dates),
        rule='Same eligible dates across real/null; any unexecuted end-of-tape shadow mark excludes its source date before risk comparison. Actual resumed GAP exits remain.',
        calendar=cal.contract()))
    summary={};realscored=None
    for name,raw in frames.items():
        d=raw[raw.date.isin(dates)].copy().reset_index(drop=True)
        assert d.price_basis.eq('mid').all() and d.fee_charged_per_oz.eq(0).all() and d.entry_spread.eq(0).all()
        d['exit_available_ns']=d.exit_ns+latency
        d['feedback_available_ns']=d.exit_available_ns
        d['outcome_observed']=True
        d=contextualize(d,dates)
        if name=='real':d=add_flow(d,captures(),cfg)
        # Native flow is not reused with randomized prices: the null has no valid
        # matched MBO mechanism. Missing-flow behavior is explicitly tested.
        base,_=run_manager(d,ManagerConfig(**parent['manager']))
        chosen=base[base.taken & (base.day>=cfg['warmup_days'])].copy()
        assert (chosen.entry_ns.to_numpy()[1:]>=chosen.exit_available_ns.to_numpy()[:-1]).all()
        episodes=make_episodes(d,cfg)
        scores=score_entries(chosen,episodes,cfg)
        assert (scores.max_used_feedback_ns<=scores.entry_ns).all()
        res,scores=assess(scores,cfg,out,name,dates[cfg['warmup_days']:])
        res['support']=dict(episodes=len(episodes),entries=len(scores),
            local_supported=float(scores.local_supported.mean()),
            context_supported=float(scores.context_supported.mean()),
            flow_known=float(scores.flow.ne(-2).mean()),
            hot2_updated=float(scores.hot2_updated.mean()),
            flow_hot_updated=float(scores.hot2_flow_updated.mean()),
            changed_feedback_clock_ns=latency)
        summary[name]=res
        if name=='real':
            realscored=scores
            episodes.to_parquet(out/'real_episodes.parquet',index=False)
            base.to_parquet(out/'real_all_decisions.parquet',index=False)
        dump(out/(name+'_summary.json'),res)
        print(name, {k:round(v['net'],2) for k,v in res['H2'].items()},flush=True)
    dump(out/'random_controls.json',random_controls(realscored,cfg,dates[cfg['warmup_days']:]))
    dump(out/'summary.json',summary)
    dump(out/'completion.json',dict(status='SCORES_COMPLETE_MTM_PENDING',dates=dates,
        evaluation_start=cfg['evaluation_start'],warmup_days=cfg['warmup_days'],
        scope='Same parent admissions for every risk policy; zero-size decisions retain that reserved interval, no replacement entry. All dates known research history.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();run(a.out)
