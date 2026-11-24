"""Count causally matured prior trades at the currently proposed same-side price, without reading cash PnL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .verify import NS, _sha


def run(study,out):
    dates=[d for d in json.loads((study/'protocol.json').read_text())['dates'] if '2025-10-01'<=d<'2026-03-01']
    rows=[]
    for day in dates:
        root=study/'days'/day
        if not (root/'entries.parquet').exists(): continue
        origin=pd.read_parquet(root/'origins.parquet',columns=['origin_id','decision_ns','eligible','segment'])
        entries=pd.read_parquet(root/'entries.parquet',columns=['entry_id','origin_id','side','entry_mode','entry_level'])
        outcomes=pd.read_parquet(root/'outcomes.parquet',filters=[('policy_id','=',0)],
                                 columns=['entry_id','status','entry_offset_ns','exit_offset_ns'])
        merged=entries.merge(outcomes,on='entry_id',validate='one_to_one').merge(origin,on='origin_id',validate='many_to_one')
        for mode,x in merged.groupby('entry_mode'):
            histories={s:[[],[]] for s in [-1,1]};prev=None
            for stamp,g in x.groupby('decision_ns',sort=True):
                if not g.eligible.all() or len(g)!=2: raise ValueError('Incomplete opportunity')
                sg=g.segment.iloc[0]
                if prev!=sg: histories={s:[[],[]] for s in [-1,1]}
                prev=sg
                active=g[g.entry_offset_ns.ge(0)].sort_values('entry_offset_ns')
                winner=-1 if len(active)==0 or (len(active)>1 and active.entry_offset_ns.iloc[0]==active.entry_offset_ns.iloc[1]) else active.entry_id.iloc[0]
                for a in g.itertuples(index=False):
                    for history_name,hist in zip(['past_executed_oco','both_virtual_sides'],histories[a.side]):
                        for minutes in [90,180]:
                            settled=[(px,stamp-end) for px,end in hist if 0<stamp-end<=minutes*60*NS]
                            price=np.array([p for p,_ in settled]); ages=np.array([age for _,age in settled])
                            for ticks in [0,2,5,10]:
                                matches=np.abs(price-a.entry_level)<=ticks*.1+1e-7
                                ages_matched=ages[matches]
                                rows.append((day,mode,a.side,history_name,minutes,ticks,len(settled),len(ages_matched),
                                             min(ages_matched)/NS if len(ages_matched) else np.nan))
                for a in g.itertuples(index=False):
                    if a.status!=1: continue
                    end=int(stamp)+int(a.exit_offset_ns)
                    if end>=stamp+720*NS: raise ValueError('Native horizon crossed next decision')
                    if a.entry_id==winner: histories[a.side][0].append((a.entry_level,end))
                    histories[a.side][1].append((a.entry_level,end))
    df=pd.DataFrame(rows,columns=['date','mode','side','observation','minutes','width_ticks','any_price_support','near_support','youngest_s'])
    for n in [1,2,3,5]:
        df[f'at_least_{n}']=df.near_support.ge(n)
    df['any_3']=df.any_price_support.ge(3)
    gcols=['mode','side','observation','minutes','width_ticks'];items=[]
    for label,block in [('full',df),('dec_feb',df[df.date>='2025-12-01'])]:
        for key,g in block.groupby(gcols):
            items.append(dict(zip(gcols,key),split=label,eligible_arm_opportunities=len(g),days=g.date.nunique(),
                any_price_at_least_3=int(g.any_3.sum()),**{f'near_at_least_{n}':int(g[f'at_least_{n}'].sum()) for n in [1,2,3,5]},
                independent_days_at_least_3=g.loc[g.at_least_3,'date'].nunique(),
                youngest_median_s=None if g.youngest_s.isna().all() else g.youngest_s.median()))
    out.mkdir(parents=True,exist_ok=False)
    target=out/'matured_address_support.csv';pd.DataFrame(items).to_csv(target,index=False)
    (out/'receipt.json').write_text(json.dumps(dict(outcome_columns=['status','entry_offset_ns','exit_offset_ns'],
        source=_sha(study/'receipt.json'),code=_sha(Path(__file__)),table=_sha(target),last_market_date=dates[-1]),indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.study,a.out)
