"""Count pre-March differences between stored brackets and decimal half-even at native half ticks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import _sha


def half_even(numerator,denominator):
    n=np.asarray(numerator,dtype=np.int64);q,r=np.divmod(n,denominator)
    return q+((2*r>denominator)|((2*r==denominator)&(q%2==1)))


def run(study,out):
    cfg=json.loads((study/'protocol.json').read_text()); dates=[d for d in cfg['dates'] if d<'2026-03-01']
    rows=[];witness=[]
    for date in dates:
        day=study/'days'/date;fp=day/'fills.parquet'
        if not fp.exists():continue
        f=pd.read_parquet(fp,columns=['world','gid','cid','side','template','cost','target','stop'])
        f=f[f.cost.eq('base')].copy()
        g=pd.read_parquet(day/'games.parquet',columns=['world','gid','lower','upper'])
        y=f.merge(g,on=['world','gid'],validate='many_to_one');lo=np.rint(20*y.lower).to_numpy(np.int64);hi=np.rint(20*y.upper).to_numpy(np.int64)
        side=y.side.to_numpy();edge=np.where(side==1,lo,hi);w=hi-lo
        center=half_even(2*edge+side*w,4);far=half_even(20*edge+17*side*w,40)
        target=np.where(y.template=='center',center,far);guard=half_even(edge,2)-side
        sl=half_even(10*edge-side*w,20);stop=np.where(side==1,np.minimum(sl,guard),np.maximum(sl,guard))
        y['target_diff']=target-np.rint(10*y.target).to_numpy(np.int64);y['stop_diff']=stop-np.rint(10*y.stop).to_numpy(np.int64)
        y['any_diff']=(y.target_diff!=0)|(y.stop_diff!=0)
        y['target_changed']=y.target_diff!=0;y['stop_changed']=y.stop_diff!=0
        for (world,template),p in y.groupby(['world','template']):
            rows.append(dict(date=date,world=world,template=template,offers=len(p),affected=p.any_diff.sum(),
                any_games=p.gid.nunique(),affected_games=p.loc[p.any_diff,'gid'].nunique(),
                target_changed=p.target_changed.sum(),stop_changed=p.stop_changed.sum(),
                upward_target=int((p.target_diff>0).sum()),downward_target=int((p.target_diff<0).sum()),
                max_abs_tick_delta=int(np.max(np.abs(p[['target_diff','stop_diff']].to_numpy())))))
        if len(witness)<25:
            witness.extend(y[(y.world=='real')&y.any_diff].head(1).assign(date=date).to_dict('records'))
    data=pd.DataFrame(rows);out.mkdir(parents=True,exist_ok=False)
    target=out/'tick_rounding_by_date_world.csv';data.to_csv(target,index=False)
    report=dict(days=len(dates),pre_march_only=True,upstream_protocol=_sha(study/'protocol.json'),table_sha=_sha(target),
      controls='One base cost row per (world, gid, native candidate, template); stress preserves the same bracket before execution.',
      sample=witness)
    (out/'receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=run(a.study,a.out);print(r.assign(group=np.where(r.world=='real','real','sign worlds')).groupby('group')[['offers','affected','target_changed','stop_changed']].sum())
