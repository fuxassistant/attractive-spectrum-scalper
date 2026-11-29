"""Verify decision-clock alignment on physically truncated BBO and replay economic network heads."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from labels import HERE,RUN,NS,OLD,archive,clock
import importlib.util
spec=importlib.util.spec_from_file_location('cross_clock_network',HERE/'train.py')
fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(fit)
study=fit.study


def prefixes(meta,marks):
    sessions=pd.read_csv(OLD/'data/sessions.csv').set_index(['date','symbol'])
    dates=sorted(meta.date.unique());samples=[];cat=archive.replay.source_catalog()
    for day in np.linspace(0,len(dates)-1,15,dtype=int):
        rows=meta[meta.date.eq(dates[day])];row=rows.iloc[len(rows)//2]
        tab=pq.read_table(Path(cat[row.utc_date][0]['market'])/'quotes.parquet',columns=['available_ns','bid_nano','ask_nano'],
             filters=[('available_ns','>=',int(row.segment_start)),('available_ns','<=',int(row.signal_ns))],use_threads=False)
        tt=tab['available_ns'].to_numpy();idx=np.r_[np.diff(tt)!=0,True];tt=tt[idx]
        assert tt[-1]==row.signal_ns and tt[0]==row.segment_start
        mid=((tab['bid_nano'].to_numpy()[idx]+tab['ask_nano'].to_numpy()[idx])//2)
        zero=int(sessions.loc[(row.date,row.symbol),'zero'])
        for c in [2,5]:
            qt,sign=clock(tt,mid,zero,c)
            age=(row.signal_ns-qt[-1])/NS if len(qt) else np.nan
            direct=row.side*sign[-1] if len(qt) else 0
            expected=marks.loc[row.origin_id]
            np.testing.assert_allclose(age,expected[f'age_{c}'],equal_nan=True,rtol=1e-6)
            assert direct==expected[f'alignment_{c}']
            samples.append(dict(origin_id=int(row.origin_id),scale=c,age=age,alignment=direct))
    pd.DataFrame(samples).to_csv(HERE/'prefix_replays.csv',index=False)


def main():
    torch.set_num_threads(1)
    d=study.data(study.DATA)
    d['mask_index']=json.loads((study.DATA/'schema.json').read_text())['channels'].index('observed')
    source=np.load(study.HERE/'early_risk.npz');d['p']=source['p'];d['v'][:,1]=source['y']
    meta=pd.read_parquet(study.DATA/'meta.parquet',columns=['origin_id','date','signal_ns','segment_start','side','symbol','utc_date'])
    marks=pd.read_parquet(HERE/'labels.parquet').set_index('origin_id').loc[d['ids']]
    prefixes(meta,marks);core=d['local'];reports=[]
    for c in [2,5]:
        fit.prepare(d,c,marks,core)
        for arch in ['lstm','ssd']:
            folder=HERE/'models'/f'{arch}_{c}'
            p=pd.read_parquet(folder/'predictions.parquet').set_index('origin_id',verify_integrity=True)
            assert len(p)==691672
            for fid in [0,21,43]:
                ck=torch.load(folder/f'fold{fid}.pt',map_location='cpu',weights_only=True)
                net=study.Panel(d['seq'].shape[-1]*2,d['local'].shape[1]*2,arch)
                net.load_state_dict(ck['network']);net.eval()
                f=d['folds'][fid];ix=np.linspace(f['test_start_idx'],f['test_stop']-1,61,dtype=int)
                with torch.inference_mode():
                    ev,side,ca=net(*study.tensor_batch(d,ix,True));ca=ca*3
                    got=torch.column_stack([ev.sigmoid(),side.sigmoid(),ca[:,0]-ca[:,1],ca[:,2]-ca[:,3]]).numpy()
                ref=p.loc[d['ids'][ix],['p_reach','p_break','p_follow','ev_follow','ev_invert']].to_numpy()
                np.testing.assert_allclose(ref,got,rtol=3e-5,atol=5e-6)
                reports.append(dict(arch=arch,scale=c,fold=fid,checked=len(ix),max_error=float(np.abs(ref-got).max())))
    pd.DataFrame(reports).to_csv(HERE/'reproduction.csv',index=False)
    print('30 physically truncated prefixes and',len(reports),'replayed generations',flush=True)


if __name__=='__main__':main()
