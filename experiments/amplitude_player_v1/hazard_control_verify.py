"""Scalar independent reconstruction of the first-admission raffle and three frozen ledgers."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .learner import ROOT,digest,dump_json


def scalar_uniform(seed,episode,minute):
    mask=(1<<64)-1
    x=(seed*0x9E3779B97F4A7C15+episode*0xBF58476D1CE4E5B9+minute*0x94D049BB133111EB+0xA829BD003B7CAE2F)&mask
    x=((x^(x>>30))*0xBF58476D1CE4E5B9)&mask
    x=((x^(x>>27))*0x94D049BB133111EB)&mask
    return ((x^(x>>31))>>11)/2**53


def single_logits(row,weights):
    a=row.age_min/30.
    c=float(row.kind_code==1)
    r=float(row.kind_code==2)
    z=[1.,a]+[max(0.,row.age_min-k)/30. for k in (10,30,60,90)]+[
        row.side,c,r,a*c,a*r,row.side*c,row.side*r]
    return math.exp(sum(u*v for u,v in zip(z,weights)))


def verify(root=ROOT):
    out=root/'posthoc_hazard_v1'
    fit=json.loads((out/'hazard_seal.json').read_text())
    if fit['source_sha']!=digest(Path(__file__).with_name('hazard_control.py')):raise ValueError('Fitted source changed')
    records={}
    overall=[]
    for label in ['test','late']:
        run=root/(label+'_run_v1')
        if json.loads((run/'action_seal.json').read_text())['stops']!=digest(run/'stop_values.parquet'):
            raise ValueError('A frozen stop differs on a potential random entry')
        folder=out/label
        seal=json.loads((folder/'entry_seal.json').read_text())
        for name,k in [('event_catalog.parquet','event_catalog'),('schedule.parquet','schedule'),('first_orders.npz','orders')]:
            if digest(folder/name)!=seal[k]:raise ValueError('Random entry roster changed')
        cat=pd.read_parquet(folder/'event_catalog.parquet')
        ep=pd.read_parquet(folder/'schedule.parquet')
        frozen=np.load(folder/'first_orders.npz')['orders']
        actual=pd.read_parquet(run/'entry_orders.parquet').set_index('episode_id').loc[ep.episode_id,'active'].to_numpy()
        clock_groups=cat.groupby(['slot','decision_minute'],sort=True)
        seeds=[0,127,8191]
        picked=np.full((len(seeds),len(ep)),-1,np.int64)
        survival=np.ones(len(ep))
        expected=np.zeros(len(cat))
        for (i,m),block in clock_groups:
            tickets=[single_logits(v,fit['coefficients']) for v in block.itertuples()]
            total=1+sum(tickets)
            for pos,ticket in zip(block.index,tickets):
                expected[pos]=survival[i]*ticket/total
            survival[i]/=total
            for j,seed in enumerate(seeds):
                if picked[j,i]!=-1:continue
                ticket=scalar_uniform(seed,int(ep.episode_id.iat[i]),int(m))*total
                running=0.
                for order,v in zip(block.event_id,tickets):
                    running+=v
                    if ticket<running:
                        picked[j,i]=order
                        break
        reference=np.r_[cat.event_id.to_numpy(),-1][frozen[seeds]]
        if not np.array_equal(picked,reference):raise ValueError('Inconsistent scalar sampled entry')
        np.testing.assert_allclose(survival,ep.wait_probability,rtol=0,atol=2e-14)
        np.testing.assert_allclose(expected,cat.first_choice_probability,rtol=0,atol=2e-14)
        stops=pd.read_parquet(run/'stop_values.parquet').set_index('event_id').stop_action.to_dict()
        raw=pd.read_parquet(run/'score'/'event_outcomes.parquet').set_index(['event_id','arm']).net.to_dict()
        full='extended' if label=='test' else 'late'
        summary=pd.read_parquet(out/'seed_results.parquet')
        for j,seed in enumerate(seeds):
            for mode in ['hard','managed']:
                records0=summary[(summary.seed==seed)&summary.cohort.eq(full)&summary['mode'].eq(mode)].iloc[0]
                def payment(e):
                    if e<0:return 0.
                    return raw[(e,0 if mode=='hard' else stops[e])]
                amounts=[payment(e) for e in picked[j]]
                r=[payment(e) for e in actual]
                diff=[a-b for a,b in zip(r,amounts) if math.isfinite(a) and math.isfinite(b)]
                unknown=sum((not (math.isfinite(a) and math.isfinite(b))) and x!=y for a,b,x,y in zip(r,amounts,actual,picked[j]))
                np.testing.assert_allclose([np.nansum(amounts),sum(diff),unknown],
                    [records0.known_cash,records0.paired_identified_active_minus_control,records0.paired_unidentified],rtol=0,atol=1e-7)
                overall.append((label,seed,mode))
        records[label]=dict(slots=len(ep),events=len(cat),sampled_orders_compared=picked.size,
            probability_rows=len(cat)+len(ep),distinct_seed_books=len(seeds)*2)
    receipt=dict(status='PASS',source_sha=digest(Path(__file__)),records=records,books=len(overall),
        seeds=seeds,checks='Separate scalar multinomial weights, exact clock keyed draws, per-event and idle probabilities, archived gate action hash, known cash, unresolved pairs and conditional difference versus active.')
    dump_json(out/'independent_scalar_replay.json',receipt)
    print(receipt)


if __name__=='__main__':
    verify()
