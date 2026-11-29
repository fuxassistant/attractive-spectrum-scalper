"""CPU replay of both stored research models from the decision-time inputs of the final week."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'mamba'))
sys.path.insert(0,str(ROOT/'lstm'))
from mixer import MarketSSD
from network import BASE,MarketLSTM


def normalized(values,center,spread):
    present=np.isfinite(values)
    value=np.where(present,(values-center)/spread,0.).clip(-8,8)
    return np.concatenate([value,present],axis=-1).astype(np.float32)


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))


def score(family,inputs):
    raw=inputs['seq'];state=inputs['static'];p=inputs['p_break'].reshape(-1)
    support=raw[:,:,-1:];market=raw[:,:,:-1].copy()
    if family=='mamba':
        with np.load(ROOT/'mamba/normalization.npz') as n:
            market[support[:,:,0]==0]=np.nan
            tokens=normalized(market,n['seq_center'],n['seq_scale'])
            extra=np.broadcast_to(np.linspace(-1.,0.,market.shape[1],dtype=np.float32)[None,:,None],support.shape)
            tokens=np.concatenate([tokens,support,extra],axis=-1)
            static=normalized(state,n['local_center'],n['local_scale'])
        risk=np.column_stack([np.nan_to_num((p-.5)*2),np.isfinite(p)])
        config=json.loads((ROOT/'mamba/runs/core/config.json').read_text())
        model=MarketSSD(tokens.shape[-1],static.shape[-1],width=config['width'],layers=config['layers'],
                        dropout=config['dropout'],d_state=config['d_state'])
        checkpoint=torch.load(ROOT/'mamba/runs/core/gen_43.pt',weights_only=True,map_location='cpu')
    else:
        with np.load(ROOT/'lstm/normalization/2026-08-31.npz') as n:
            tokens=np.concatenate([normalized(market,n['sloc'],n['sspan']),support],axis=-1)
            static=normalized(state,n['loc'],n['span'])
        clip=np.nan_to_num(p,nan=.5).clip(.005,.995)
        risk=np.column_stack([np.log(clip/(1-clip)),np.isfinite(p)])
        state_dict=torch.load(ROOT/'lstm/runs/base/2026-08-31/weights.pt',weights_only=True,map_location='cpu')
        model=MarketLSTM(state_dict['seq_size'],state_dict['static_size'],BASE)
        checkpoint=state_dict['state']
    model.load_state_dict(checkpoint,strict=True)
    model.eval()
    with torch.inference_mode():
        br,reach,side,cash=model(tensor(tokens),tensor(static),tensor(risk))
        ev=cash[:,:2]-cash[:,2:] if family=='mamba' else cash
        return torch.cat([br.sigmoid()[:,None],reach.sigmoid(),side.sigmoid(),ev*tensor(inputs['scale'])[:,None]],axis=1).numpy()


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--row',type=int,default=0,help='zero-based opportunity within the exported week')
    args=arg.parse_args();torch.set_num_threads(1)
    with np.load(HERE/'inputs.npz') as inputs, np.load(HERE/'expected.npz') as reference:
        n=len(inputs['origin_id'])
        if not 0<=args.row<n:arg.error(f'row must be between 0 and {n-1}')
        print('origin_id',int(inputs['origin_id'][args.row]),'signals verified',n)
        results={}
        for family in ['mamba','lstm']:
            out=score(family,inputs)
            np.testing.assert_allclose(reference[family],out,atol=2e-5,rtol=3e-5)
            values=out[args.row]
            results[family]={'p_break':float(values[0]),'p_reach_15':float(values[2]),'p_follow_15':float(values[5]),
                             'ev_follow':float(values[7]),'ev_invert':float(values[8]),
                             'max_abs_error':float(np.max(np.abs(out-reference[family])))}
        print(json.dumps(results,indent=2))


if __name__=='__main__':main()
