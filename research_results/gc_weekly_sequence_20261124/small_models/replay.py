"""Recompute stored forecasts and test order sensitivity of realized pre-entry packet histories."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from study import HERE,DATA,Panel,data,tensor_batch


def outputs(model,batch):
    event,side,cash=model(*batch)
    cash=cash*3
    return torch.column_stack([event.sigmoid(),side.sigmoid(),cash[:,0]-cash[:,1],cash[:,2]-cash[:,3]]).numpy()


def intervene(batch,effort_indices):
    raw,valid,local,risk=batch
    position=torch.arange(raw.shape[1])[None,:].expand_as(valid)
    first=raw.shape[1]-valid.sum(1,keepdim=True)
    other=(first+raw.shape[1]-2-position).clamp(min=0,max=raw.shape[1]-1)
    take=torch.where(valid&(position<raw.shape[1]-1),other,position)
    flipped=raw.gather(1,take[:,:,None].expand_as(raw))
    assert torch.equal(flipped[:,-1],raw[:,-1])
    # Keep price, duration, static state and current packet fixed. Only
    # the older volume/flow histories move together under the second intervention.
    effort=raw.clone()
    effort[:,:,effort_indices]=flipped[:,:,effort_indices]
    return {'reverse_past':(flipped,valid,local,risk),'reverse_effort_only':(effort,valid,local,risk)}


def main():
    torch.set_num_threads(1)
    d=data(DATA)
    channels=json.loads((DATA/'schema.json').read_text())['channels']
    d['mask_index']=channels.index('observed')
    volume=[channels.index(k) for k in ['log_volume','log_contracts_per_dollar','side_aggressor',
                                        'side_early_aggressor','side_late_aggressor','late_volume_share']]
    volume+= [len(channels)+i for i in volume]
    original=np.load(HERE/'risk.npz');early=np.load(HERE/'early_risk.npz')
    reports=[];audits=[]
    for folder in sorted((HERE/'trained').iterdir()):
        if not (folder/'predictions.parquet').exists():continue
        predicted=pd.read_parquet(folder/'predictions.parquet').set_index('origin_id')
        fast='fast' in folder.name
        source=early if fast else original
        d['p']=source['p']
        label=source['y'] if fast else d['v'][:,1]
        for foldid in [0,21,43]:
            ck=torch.load(folder/f'fold{foldid}.pt',map_location='cpu',weights_only=True)
            assert ck['fold']==foldid
            net=Panel(d['seq'].shape[-1]*2,d['local'].shape[-1]*2,ck['mode'])
            net.load_state_dict(ck['network']);net.eval()
            fold=d['folds'][foldid];lo,hi=fold['test_start_idx'],fold['test_stop']
            arrs={key:[] for key in ['recorded','reverse_past','reverse_effort_only']}
            with torch.inference_mode():
                for start in range(lo,hi,512):
                    ix=np.arange(start,min(start+512,hi))
                    batch=tensor_batch(d,ix,ck['risk'])
                    for key,v in [('recorded',batch),*intervene(batch,volume).items()]:
                        arrs[key].append(outputs(net,v))
            obs=np.concatenate(arrs['recorded'])
            ref=predicted.loc[d['ids'][lo:hi],['p_reach','p_break','p_follow','ev_follow','ev_invert']].to_numpy()
            np.testing.assert_allclose(ref,obs,rtol=3e-5,atol=6e-6)
            audits.append(dict(model=folder.name,fold=foldid,rows=len(ref),max_error=float(np.max(abs(obs-ref)))))
            ys=[d['v'][lo:hi,0],label[lo:hi],d['v'][lo:hi,2]]
            for intervention in ['reverse_past','reverse_effort_only']:
                alt=np.concatenate(arrs[intervention])
                for j,(head,y) in enumerate(zip(['reach','break','side'],ys)):
                    known=np.isfinite(y);y=y[known]
                    p=obs[known,j].clip(1e-7,1-1e-7);q=alt[known,j].clip(1e-7,1-1e-7)
                    base=-np.log(np.where(y>0,p,1-p));changed=-np.log(np.where(y>0,q,1-q))
                    reports.append(dict(model=folder.name,fold=foldid,intervention=intervention,head=head,known=len(y),
                        mean_abs_probability_change=np.abs(q-p).mean(),sign_changed=np.sum((q>=.5)!=(p>=.5)),
                        ll_original=base.mean(),ll_change=(changed-base).mean()))
    pd.DataFrame(audits).to_csv(HERE/'reproduced.csv',index=False)
    pd.DataFrame(reports).to_csv(HERE/'input_order.csv',index=False)
    print('replayed',len(audits),'model generations',flush=True)


if __name__=='__main__':main()
