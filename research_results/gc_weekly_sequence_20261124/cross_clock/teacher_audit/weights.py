"""Rebuild inputs from raw arrays, replay checkpoints and reproduce first-month training weights."""
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from economics import HERE,CROSS,RUN
sys.path.insert(0,str(RUN/'small_models'))
import study

NAMES=['p_reach','p_break','p_follow','ev_follow','ev_invert']


def hash_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def stats(x):
    a=x.reshape(-1,x.shape[-1]);a=a[::max(1,len(a)//100000)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        lo,mid,hi=np.nanpercentile(a,[25,50,75],axis=0)
        sd=np.nanstd(a,axis=0)
    center=np.where(np.isfinite(mid),mid,0.)
    width=np.select([hi-lo>.001,sd>.001],[hi-lo,sd],default=1.)
    return center.astype('float32'),width.astype('float32')


def transform(a,s):
    valid=np.isfinite(a)
    values=np.clip(np.where(valid,(a-s[0])/s[1],0),-8,8)
    return torch.from_numpy(np.concatenate([values,valid],axis=-1).astype('float32'))


class Inputs:
    def __init__(self):
        folder=RUN/'small_bricks'
        folds=json.loads((folder/'folds.json').read_text())
        self.folds=folds;self.stop=folds[0]['train_stop']
        self.schema=json.loads((folder/'schema.json').read_text());self.mask=self.schema['channels'].index('observed')
        with np.load(folder/'arrays.npz') as a:
            self.seq=a['seq'];self.ids=a['origin_id'];base=a['static']
        mark=pd.read_parquet(CROSS/'labels.parquet',columns=['origin_id','age_5','alignment_5','follow_5','opp_5'])
        timer=pd.read_parquet(CROSS/'timer_full.parquet')
        risk=np.load(RUN/'small_models/early_risk.npz')
        for v in [risk['origin_id'],mark.origin_id,timer.origin_id]:np.testing.assert_array_equal(self.ids,v)
        self.p=risk['p'];self.early=risk['y']
        age=mark.age_5.to_numpy().astype('float32')
        direction=mark.alignment_5.to_numpy().astype('float32')
        self.ctx=np.column_stack([base,np.where(np.isfinite(age),direction,np.nan),np.log1p(age)])
        self.sseq=stats(self.seq[:self.stop]);self.sctx=stats(self.ctx[:self.stop])
        self.truth={}
        for name,f,i in [('5',mark.follow_5.to_numpy(),mark.opp_5.to_numpy()),('timer',timer.timer_f.to_numpy(),timer.timer_i.to_numpy())]:
            valid=np.isfinite(f)&np.isfinite(i);hit=np.maximum(f,i)>=1.
            self.truth[name]=np.column_stack([np.where(valid,hit,np.nan),self.early,
                np.where(valid&hit,f>i,np.nan),f,i]).astype('float32')
        self.truth['5_hidden_large']=self.truth['5']
        for arr,st in [(self.seq[:self.stop],self.sseq),(self.ctx[:self.stop],self.sctx)]:
            for aa,bb in zip(st,study.norm_fit(arr)):np.testing.assert_array_equal(aa,bb)
    def input(self,rows,hidden):
        x=self.seq[rows];context=self.ctx[rows]
        if hidden:context[:,-2:]=np.nan
        p=self.p[rows];p=torch.from_numpy(np.column_stack([np.nan_to_num(2*p-1),np.isfinite(p)]).astype('float32'))
        valid=x[:,:,self.mask]>0
        assert np.all(np.diff(valid.astype('int8'),axis=1)>=0)
        return transform(x,self.sseq),torch.from_numpy(valid),transform(context,self.sctx),p
    def model(self,arch):
        return study.Panel(2*self.seq.shape[-1],2*self.ctx.shape[-1],arch)


def forward(x,arch,mode):
    h=mode=='5_hidden_large'
    dest=CROSS/'models'/(arch+'_'+mode)
    saved=pd.read_parquet(dest/'predictions.parquet')
    stop=x.folds[0]['test_start_idx'];np.testing.assert_array_equal(saved.origin_id,x.ids[stop:])
    fits=pd.read_csv(dest/'fits.csv')
    original=pd.read_csv(CROSS/'models'/(arch+'_5')/'fits.csv')
    discrete=[c for c in fits if c!='mean_loss']
    pd.testing.assert_frame_equal(original[discrete],fits[discrete])
    out=[]
    for fid in [0,21,43]:
        f=x.folds[fid];lo=f['test_start_idx'];hi=f['test_stop']
        checkpoint=torch.load(dest/f'fold{fid}.pt',weights_only=True,map_location='cpu')
        assert checkpoint['fold']==fid and checkpoint['mode']==arch and checkpoint['risk']
        net=x.model(arch);net.load_state_dict(checkpoint['network']);net.eval()
        maximum=0;count=0
        with torch.inference_mode():
            for start in range(lo,hi,512):
                rows=np.arange(start,min(start+512,hi))
                features=x.input(rows,h)
                if h:
                    c=features[2];w=c.shape[1]//2
                    assert (c[:,[w-2,w-1,2*w-2,2*w-1]]==0).all()
                ev,side,money=net(*features);cash=money*3
                got=torch.column_stack([ev.sigmoid(),side.sigmoid(),cash[:,0]-cash[:,1],cash[:,2]-cash[:,3]]).numpy()
                orig=saved.iloc[rows-stop][NAMES].to_numpy()
                np.testing.assert_allclose(got,orig,rtol=3e-5,atol=5e-6)
                maximum=max(maximum,float(np.abs(orig-got).max()));count+=len(rows)
        out.append(dict(model=arch+'_'+mode,fold=fid,probes=count,maximum_error=maximum,
                        weights_file_sha256=hashlib.sha256((dest/f'fold{fid}.pt').read_bytes()).hexdigest()))
    return out


def train_fold_zero(x,arch,mode):
    # Production module supplies only the network architecture and loss. All rows,
    # targets, normalizers, tensors, sampling, optimizer and forward checks are rebuilt here.
    torch.manual_seed(81013);model=x.model(arch)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.003)
    rng=np.random.default_rng(81013);pool=rng.choice(np.arange(x.stop),24576,replace=False)
    ys=x.truth[mode];losses=[];logs=[];model.train()
    for _ in range(4):
        permutation=rng.permutation(pool);logs.append(hash_array(permutation))
        for start in range(0,len(pool),256):
            ix=permutation[start:start+256]
            loss=study.objective(model(*x.input(ix,mode=='5_hidden_large')),torch.from_numpy(ys[ix]))
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step();losses.append(loss.item())
    dest=CROSS/'models'/(arch+'_'+mode)
    file=dest/'fold0.pt'
    saved=torch.load(file,map_location='cpu',weights_only=True)['network']
    current=model.state_dict()
    delta={key:float((v-current[key]).abs().max()) for key,v in saved.items()}
    actual=float(np.mean(losses));expected=pd.read_csv(dest/'fits.csv').iloc[0]
    err=abs(float(expected.mean_loss)-actual)
    result=dict(model=arch+'_'+mode,updates=len(losses),known_pool=len(pool),original_mean_loss=expected.mean_loss,
                reconstructed_mean_loss=actual,max_weight_difference=max(delta.values()),parameters_at_most_1e_6=int(sum(v<=1e-6 for v in delta.values())),
                parameter_tensors=len(delta),mean_loss_error=err,epoch_permutations_sha256=logs)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--refit',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    x=Inputs()
    norms=dict(first_month_count=x.stop,seq_shape=list(x.seq.shape),context_shape=list(x.ctx.shape),
        reference_equal=True,sequence_center_sha256=hash_array(x.sseq[0]),sequence_width_sha256=hash_array(x.sseq[1]),
        static_center_sha256=hash_array(x.sctx[0]),static_width_sha256=hash_array(x.sctx[1]),
        unhidden_coarse_inputs=['side times last Re500 direction','log1p seconds since last Re500 packet'],hidden_columns=4,
        timer_has_identical_features=True,hidden_has_identical_targets=True)
    (HERE/'normalization.json').write_text(json.dumps(norms,indent=2),encoding='utf-8')
    variants=[(a,m) for a in ['lstm','ssd'] for m in ['5_hidden_large','timer']]
    if args.refit:
        reports=[]
        for a,m in variants:
            reports.append(train_fold_zero(x,a,m))
            (HERE/'refits.json').write_text(json.dumps(reports,indent=2))
            print(reports[-1],flush=True)
    else:
        reports=[]
        for a,m in variants:
            reports.extend(forward(x,a,m));pd.DataFrame(reports).to_csv(HERE/'forecasts_reproduced.csv',index=False)
            print(a,m,reports[-1],flush=True)


if __name__=='__main__':main()
