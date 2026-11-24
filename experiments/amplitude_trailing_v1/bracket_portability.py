"""Reprice two frozen GC organizers with exact half-even brackets versus archived binary snapping."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes, kernel as entry
from . import kernel, profit_data
from .rotation_tick_census import half_even
from .verify import NS, _sha

ROYALS=[('build_half',.5,1,2),('profit_085',.85,17,20)]
VARIANTS=np.array([[0,0,-1.,0,np.nan,0],[0,0,.5,.35,np.nan,0]])
TCOLS=['side','enter','confirm','target','stop','hold','grace','adverse']


def brackets(low,high,side,num,den):
    w=high-low;edge=low if side==1 else high
    snap=lambda v:round(float(np.rint(v/.1))*.1,8)
    g=snap(edge)-side*.1; old=snap(edge-side*.1*w);old=round(min(old,g) if side==1 else max(old,g),8)
    legacy=np.array([side,snap(edge+side*.15*w),max(.1,snap(.12*w)),snap(edge+side*(num/den)*w),old,540,0,0])
    low2,high2=round(low*20),round(high*20);edge2=low2 if side==1 else high2;w2=high2-low2
    px=half_even(20*edge2+side*3*w2,40)
    conf=max(1,half_even(3*w2,50))
    target=half_even(den*edge2+side*num*w2,2*den)
    guard=half_even(edge2,2)-side
    stop=half_even(10*edge2-side*w2,20);stop=min(stop,guard) if side==1 else max(stop,guard)
    exact=np.array([side,px/10.,conf/10.,target/10.,stop/10.,540,0,0])
    return legacy,exact


def run_plan(tape,origin,plan,base,risk):
    code=int(base[0]);res=dict(status_hard=code,status_fast=code,net_hard=0. if code in (0,3) else base[3],
        net_fast=0. if code in (0,3) else base[3],entry_offset=-1,entry_price=np.nan,gate_ns=-1,
        exit_hard=-1,exit_fast=-1,reason_hard=int(base[11]),reason_fast=int(base[11]))
    if np.isfinite(base[9]):
        offset=int(base[9]); res['entry_offset']=offset;res['entry_price']=base[7]
        res['gate_ns']=profit_data.first_profit(*tape,origin+offset,base[7],int(plan[0]),plan[4],plan[3],risk,.30,.25,540)[0]
        y=kernel.run_exits(*tape,origin,offset,int(plan[0]),base[7],plan[3],plan[4],540.,risk,VARIANTS,100.,.30,5.,.1)
        for name,v in zip(['hard','fast'],y):
            res['status_'+name]=int(v[0]);res['net_'+name]=v[3]
            res['exit_'+name]=int(v[10]) if np.isfinite(v[10]) else -1
            res['reason_'+name]=int(v[11])
    return res


def simulate(task):
    date,out=task
    if date>='2026-03-01':raise ValueError('Pre-March development only')
    day=episodes.load_native(date); grid=episodes.make_origins(day,(360,),120,'00:15','20:15')
    ends=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)];offset=grid.decision_ns.iloc[0];rows=[]
    for o in grid.itertuples(index=False):
        seconds=(o.decision_ns-offset)//NS; build=seconds%720==0; profit=seconds>=8*3600
        if not (build or profit):continue
        for label,_,num,den in ROYALS:
            if (label=='build_half' and not build) or (label=='profit_085' and not profit):continue
            phase=int(((seconds-8*3600)//120)%6) if label=='profit_085' else 0
            accepted=o.eligible and o.width>=.50
            root=dict(date=date,origin_ns=o.decision_ns,scenario=label,phase=phase,eligible=accepted,
                      exact_width_admission_disagrees=bool(o.eligible and (round(20*o.upper)-round(20*o.lower)>=10)!=accepted),
                      source_side_nearest_tie_disagrees=False,level_changes=0,entry_level_changed=False,
                      stop_changed=False,target_changed=False,confirm_changed=False,risk=max(.5,.25*o.width) if accepted else .5)
            if not accepted:
                for method in ['binary','exact']:
                    root.update({method+'_'+k:v for k,v in dict(status_hard=4,status_fast=4,net_hard=0.,net_fast=0.,
                                 entry_offset=-1,entry_price=np.nan,gate_ns=-1,exit_hard=-1,exit_fast=-1,reason_hard=-1,reason_fast=-1).items()})
            else:
                side=1 if o.position_frac<=.5 else -1;low=o.lower;high=o.upper
                root['source_side_nearest_tie_disagrees']=bool((2*round(20*o.mid)<=round(20*low)+round(20*high))!=(side==1))
                binary,exact=brackets(low,high,side,num,den);root['side']=side
                changes=np.abs(binary-exact)>1e-8;root['level_changes']=int(changes.sum())
                for j,n in [(1,'entry_level_changed'),(2,'confirm_changed'),(3,'target_changed'),(4,'stop_changed')]:root[n]=bool(changes[j])
                root['binary_trigger'],root['exact_trigger'],root['binary_target'],root['exact_target']=binary[1],exact[1],binary[3],exact[3]
                start=o.quote_index;end=min(ends[np.searchsorted(ends,start,side='right')],day.t_ns.searchsorted(o.decision_ns+667*NS,'right'))
                tape=(day.t_ns[start:end],day.bid[start:end],day.ask[start:end]);ps=np.stack([binary,exact]) if changes.any() else binary[None,:]
                bases=entry.run_plans(*tape,int(o.decision_ns),ps,120.,100.,.30,5.)
                for name,plan,b in zip(['binary','exact'],ps,bases):
                    sol=run_plan(tape,int(o.decision_ns),plan,b,root['risk']);root.update({name+'_'+k:v for k,v in sol.items()})
                if not changes.any():root.update({'exact_'+k:v for k,v in sol.items()})
            rows.append(root)
    frame=pd.DataFrame(rows);path=out/'days'/(date+'.parquet');frame.to_parquet(path,index=False);return len(frame)


def check_archives(out,build,profit,dates):
    matched=[]
    for date in dates:
        day=pd.read_parquet(out/'days'/(date+'.parquet')); base=day[day.scenario=='build_half'];ps=day[day.scenario=='profit_085']
        ids=['origin_ns','side'];a=base[base.eligible].copy()
        if len(a):
            e=pd.read_parquet(build/'days'/date/'entries.parquet',columns=['entry_id','origin_id','side','entry_mode'])
            e=e[e.entry_mode=='return'].assign(origin_ns=e.origin_id*NS)
            z=pd.read_parquet(build/'days'/date/'outcomes.parquet',filters=[('policy_id','in',[0,2])],columns=['entry_id','policy_id','status','net','entry_offset_ns'])
            a=a.merge(e[ids+['entry_id']],on=ids,validate='one_to_one')
            for name,arm in [('hard',0),('fast',2)]:
                m=a.merge(z[z.policy_id==arm],on='entry_id',validate='one_to_one')
                if len(m)!=base.eligible.sum() or not np.array_equal(m.binary_entry_offset,m.entry_offset_ns) or not np.array_equal(m['binary_status_'+name],m.status):raise ValueError('Build status identity: '+date)
                if not np.allclose(m['binary_net_'+name],m.net.where(~m.status.isin([0,3]),0),rtol=0,atol=1e-7,equal_nan=True):raise ValueError('Build baseline parity: '+date)
        q=ps[ps.eligible].copy()
        if len(q):
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(profit/'days'/(date+'.parquet'));names=pf.schema_arrow.names
            wanted=ids+['scale_s','target_frac','fill_offset','gate_ns','status','net_hard','net_tight']
            y=pf.read(columns=[c for c in wanted if c in names]).to_pandas()
            m=q.merge(y[(y.scale_s==360)&(y.target_frac==.85)],on=ids,validate='one_to_one')
            if len(m)!=len(q) or not np.array_equal(m.binary_gate_ns,m.gate_ns) or not np.array_equal(m.binary_entry_offset,m.fill_offset) or not np.array_equal(m.binary_status_hard,m.status):raise ValueError('Profit gate identity: '+date)
            h=m.net_hard.where(~m.status.isin([0,3]),0)
            fast=m.get('net_tight',pd.Series(np.nan,index=m.index)).where(m.gate_ns>=0,h)
            if not np.allclose(m.binary_net_hard,h,rtol=0,atol=1e-7,equal_nan=True) or not np.allclose(m.binary_net_fast,fast,rtol=0,atol=1e-7,equal_nan=True):raise ValueError('Profit supports or leg identity: '+date)
        matched.append(dict(date=date,covered_build=int(len(a)),covered_profit=int(len(q))))
    return matched


def summarize(day):
    rows=[]
    for (date,scenario,phase),q in day.groupby(['date','scenario','phase']):
        r=dict(date=date,scenario=scenario,phase=phase,scheduled=len(q),accepted=int(q.eligible.sum()),
            changed_brackets=int(q.level_changes.gt(0).sum()),entry_trigger_changed=int(q.entry_level_changed.sum()),
            target_changed=int(q.target_changed.sum()),stop_changed=int(q.stop_changed.sum()),confirm_changed=int(q.confirm_changed.sum()),
            width_admission_would_change=int(q.exact_width_admission_disagrees.sum()),
            nearest_side_would_change=int(q.source_side_nearest_tie_disagrees.sum()),
            fills_gained=int((q.binary_entry_offset.lt(0)&q.exact_entry_offset.ge(0)).sum()),
            fills_lost=int((q.binary_entry_offset.ge(0)&q.exact_entry_offset.lt(0)).sum()),
            different_fill_time=int(q.binary_entry_offset.ne(q.exact_entry_offset).sum()),
            changed_profit_gate=int(q.binary_gate_ns.ne(q.exact_gate_ns).sum()))
        b=q.binary_net_fast-q.binary_net_hard;e=q.exact_net_fast-q.exact_net_hard
        common=b.notna()&e.notna()
        r.update(full_common=int(common.sum()),binary_advantage_on_common=float(b[common].sum()),exact_advantage_on_common=float(e[common].sum()),
             delta_change_common=float((e[common]-b[common]).sum()),unknown_pair_change=int((b.isna()!=e.isna()).sum()),
             any_changed_outcome_on_common=int((np.abs(e[common]-b[common])>1e-8).sum()))
        for name in ['binary','exact']:
            hard=q[name+'_net_hard'];fast=q[name+'_net_fast'];sig=q[name+'_gate_ns'];ef=q[name+'_entry_offset']
            z=fast-hard
            r.update({name+'_'+k:v for k,v in dict(fills=int(ef.ge(0).sum()),gates=int(sig.ge(0).sum()),
                unknown_hard=int(hard.isna().sum()),unknown_fast=int(fast.isna().sum()),
                known_hard=int(hard.notna().sum()),known_fast=int(fast.notna().sum()),paired_known=int(z.notna().sum()),
                net_hard=float(hard.sum()),net_fast=float(fast.sum()),paired_advantage=float(z.sum())).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def run(build,profit,out,workers):
    if not 1<=workers<=2:raise ValueError('Use one or two workers')
    dates=[v for v in json.loads((build/'protocol.json').read_text())['dates'] if '2025-10-01'<=v<'2026-03-01']
    cfg=dict(dates=dates,source_code=_sha(Path(__file__)),gc_kernel=_sha(Path(kernel.__file__)),
        original_build=_sha(build/'receipt.json'),original_profit=_sha(profit/'complete.json'),
        designs=ROYALS,treatments=['fixed hard','fast/previously named tight: activate .50R net, .35R trailing, 0s age, hard'],
        equal_conditions='Nearest side, width threshold, native float BBO and current R unchanged. Exactly quantize setup, confirm, target and exterior stop to the nearest tick with ties to even; report potential side/admission boundary count separately. Previous archive payment and triggers must reproduce.',
        phase='build one nonoverlapping 720s scheduler; profit six separate phases each 720s apart, exact phase 0 plus six-phase average reported.',
        no_future='First-profit and address March/April Y never requested; zero search or fitted models.')
    out.mkdir(parents=True,exist_ok=True);protocol=out/'protocol.json'
    canonical=json.loads(json.dumps(cfg))
    if protocol.exists() and json.loads(protocol.read_text())!=canonical:raise ValueError('Existing arithmetic-run contract differs')
    protocol.write_text(json.dumps(canonical,indent=2),encoding='utf8');(out/'days').mkdir(exist_ok=True)
    if (out/'receipt.json').exists():raise FileExistsError('Completed audit')
    missing=[d for d in dates if not (out/'days'/(d+'.parquet')).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(simulate,[(d,out) for d in missing])):
            if (i+1)%20==0:print('Completed native dates',i+1,'of',len(missing),flush=True)
    archive=check_archives(out,build,profit,dates); pd.DataFrame(archive).to_csv(out/'original_parity.csv',index=False)
    day=pd.concat([pd.read_parquet(out/'days'/(d+'.parquet')) for d in dates],ignore_index=True);tab=summarize(day)
    tab.to_csv(out/'date_phases.csv',index=False);summaries=[]
    for block,g in [('oct_feb',tab),('dec_feb',tab.loc[tab.date>='2025-12-01'])]:
        for name,keep,phases in [('build',g.scenario=='build_half',1),('profit_phase0',(g.scenario=='profit_085')&(g.phase==0),1),('profit_mean6',g.scenario=='profit_085',6)]:
            x=g.loc[keep];d=x.groupby('date').sum(numeric_only=True)
            a=d.mean(axis=0);all_values=d.sum().drop('phase').to_dict()
            for field in ['net_hard','net_fast','paired_advantage']:
                for convention in ['binary','exact']:
                    all_values[convention+'_'+field+'_one_account']=all_values[convention+'_'+field]/phases
            y=d.delta_change_common.to_numpy()/phases;rand=np.random.default_rng(6219)
            ci=np.quantile(y[rand.integers(0,len(y),size=(5000,len(y)))].mean(1),[.025,.975])
            summaries.append(dict(period=block,account=name,phase_count=phases,dates=len(d),**all_values,
                common_change_one_account=y.sum(),common_change_mean_day=a.delta_change_common/phases,
                change_date_ci_low=ci[0],change_date_ci_high=ci[1]))
    df=pd.DataFrame(summaries);df.to_csv(out/'summary.csv',index=False)
    receipt=dict(status='COMPLETE',last_date=max(dates),days=len(dates),original_parity=_sha(out/'original_parity.csv'),
                 protocol=_sha(protocol),summary=_sha(out/'summary.csv'),per_day=_sha(out/'date_phases.csv'),
                 native_days={d:_sha(out/'days'/(d+'.parquet')) for d in dates})
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');return df


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path);p.add_argument('profit',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=1);a=p.parse_args();z=run(a.build,a.profit,a.out,a.workers)
    print(z[['period','account','fills_gained','fills_lost','common_change_one_account']].to_string(index=False))
