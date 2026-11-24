"""Separate the large published brick context from the change to a realized-cash teacher."""
import json
import numpy as np
import pandas as pd
import torch
from train import HERE,RUN,prepare,study


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=study.data(study.DATA)
    schema=json.loads((study.DATA/'schema.json').read_text());d['mask_index']=schema['channels'].index('observed')
    marks=pd.read_parquet(HERE/'labels.parquet').set_index('origin_id').loc[d['ids']]
    risk=np.load(study.HERE/'early_risk.npz');np.testing.assert_array_equal(d['ids'],risk['origin_id'])
    d['p']=risk['p'];d['v'][:,1]=risk['y']
    prepare(d,5,marks,d['local'])
    # Keep the channel count, mask machinery, layer initialization, seed, minibatches
    # and other normalization constants identical to the full fitted networks.
    d['local'][:,-2:]=np.nan
    for arch in ['lstm','ssd']:
        dest=HERE/'models'/f'{arch}_5_hidden_large'
        if not (dest/'fits.csv').exists():study.run(d,arch,True,dest)


if __name__=='__main__':main()
