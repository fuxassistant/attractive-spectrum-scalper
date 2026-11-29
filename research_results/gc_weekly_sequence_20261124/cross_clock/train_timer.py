"""Hold the complete input fixed and retrain only the cash teacher for a pure 15-minute exit."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
import torch
from train import HERE,RUN,prepare,study
from timer import day,archive


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    meta=pd.read_parquet(study.DATA/'meta.parquet',columns=['origin_id','date','utc_date','segment_start','side','signal_ns','entry_ns'])
    marks=pd.read_parquet(HERE/'labels.parquet').set_index('origin_id').loc[meta.origin_id]
    path=HERE/'timer_full.parquet'
    if path.exists():bank=pd.read_parquet(path).set_index('origin_id').loc[meta.origin_id]
    else:
        g=meta.join(marks[['exit_5','follow_5','opp_5']],on='origin_id')
        c=archive.replay.source_catalog();rows=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for part in pool.map(lambda item:day(item,c),g.groupby('date')):rows.extend(part)
        collected=pd.concat(rows,ignore_index=True).set_index('origin_id',verify_integrity=True)
        assert len(collected)==len(meta)
        bank=collected.loc[meta.origin_id];bank.reset_index().to_parquet(path,index=False)
    earlier=pd.read_parquet(HERE/'timer_marks.parquet').set_index('origin_id')
    np.testing.assert_allclose(earlier[['timer_f','timer_i']],bank.loc[earlier.index,['timer_f','timer_i']],equal_nan=True)
    d=study.data(study.DATA);d['mask_index']=json.loads((study.DATA/'schema.json').read_text())['channels'].index('observed')
    rr=np.load(study.HERE/'early_risk.npz');d['p']=rr['p'];d['v'][:,1]=rr['y']
    np.testing.assert_array_equal(d['ids'],bank.index);np.testing.assert_array_equal(rr['origin_id'],d['ids'])
    prepare(d,5,marks,d['local'])
    f=bank.timer_f.to_numpy();i=bank.timer_i.to_numpy();hit=np.maximum(f,i)>=1
    d['v'][:,0]=np.where(np.isfinite(f),hit,np.nan)
    d['v'][:,2]=np.where(np.isfinite(f)&hit,f>i,np.nan)
    d['v'][:,3:5]=np.column_stack([f,i])
    for fold in d['folds']:
        assert meta.entry_ns.iloc[:fold['train_stop']].max()+900_100_000_000<meta.signal_ns.iat[fold['test_start_idx']]
    for arch in ['lstm','ssd']:
        dest=HERE/'models'/f'{arch}_timer'
        if not (dest/'fits.csv').exists():study.run(d,arch,True,dest)


if __name__=='__main__':main()
