"""Train the established small-clock recurrent panels on the longer, executable exits."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_models'))
import study


def prepare(d,clock,marks,core):
    y=marks[[f'follow_{clock}',f'opp_{clock}']].to_numpy(dtype=np.float32)
    valid=np.isfinite(y).all(1)
    assert np.array_equal(valid,np.isfinite(y[:,0])|np.isfinite(y[:,1]))
    hit=np.max(y,axis=1)>=1.
    d['v'][:,0]=np.where(valid,hit,np.nan)
    d['v'][:,2]=np.where(valid&hit,(y[:,0]>y[:,1]),np.nan)
    d['v'][:,3:5]=y
    direction=marks[f'alignment_{clock}'].to_numpy().astype(np.float32)
    age=marks[f'age_{clock}'].to_numpy().astype(np.float32)
    d['local']=np.column_stack([core,np.where(np.isfinite(age),direction,np.nan),np.log1p(age)])
    d['nc']=study.norm_fit(d['local'][:d['folds'][0]['train_stop']])


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--arch',nargs='+',choices=['lstm','ssd'],default=['lstm','ssd'])
    par=args.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=study.data(study.DATA)
    meta=pd.read_parquet(study.DATA/'meta.parquet',columns=['origin_id','signal_ns'])
    marks=pd.read_parquet(HERE/'labels.parquet').set_index('origin_id').loc[d['ids']]
    d['mask_index']=json.loads((study.DATA/'schema.json').read_text())['channels'].index('observed')
    source=np.load(study.HERE/'early_risk.npz');np.testing.assert_array_equal(source['origin_id'],d['ids'])
    d['p']=source['p'];d['v'][:,1]=source['y'];core=d['local']
    for clock in [2,5]:
        prepare(d,clock,marks,core)
        for fold in d['folds']:
            assert marks[f'exit_{clock}'].iloc[:fold['train_stop']].max()<meta.signal_ns.iat[fold['test_start_idx']]
        for arch in par.arch:
            dest=HERE/'models'/f'{arch}_{clock}'
            if (dest/'fits.csv').exists():continue
            study.run(d,arch,True,dest)


if __name__=='__main__':main()
