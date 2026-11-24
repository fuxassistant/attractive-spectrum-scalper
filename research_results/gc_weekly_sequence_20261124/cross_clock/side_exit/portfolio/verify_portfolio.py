"""Independently reconstruct forecast heads, quote cash, excluded uncertainty and held calendars."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;SIDE=HERE.parent;CROSS=SIDE.parent;RUN=CROSS.parent
sys.path.insert(0,str(CROSS/'teacher_audit'))
from weights import Inputs
import economics
spec=importlib.util.spec_from_file_location('frozen_portfolio_model',HERE/'train.py')
model_lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(model_lib)


def forecasts():
    x=Inputs();out=[]
    booked=pd.read_parquet(SIDE/'marks.parquet',columns=['origin_id','exit_inv']);orig=pd.read_parquet(CROSS/'labels.parquet',columns=['origin_id','exit_5'])
    times=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','signal_ns'])
    np.testing.assert_array_equal(times.origin_id,x.ids);np.testing.assert_array_equal(orig.origin_id,x.ids);np.testing.assert_array_equal(booked.origin_id,x.ids)
    for f in x.folds:
        pos=f['train_stop'];s=times.signal_ns.iat[f['test_start_idx']]
        assert max(booked.exit_inv.iloc[:pos].max(),orig.exit_5.iloc[:pos].max())<s
    for arch in ['lstm','ssd']:
        folder=HERE/arch;p=pd.read_parquet(folder/'predictions.parquet').set_index('origin_id',verify_integrity=True)
        np.testing.assert_array_equal(p.index,x.ids[x.stop:])
        cols=[z+'_'+v for z in ['inverse_original','inverse_own','wait'] for v in ['saved','gain']]+['p_opportunity','p_break']
        for j in [0,21,43]:
            net=model_lib.Controller(2*x.seq.shape[-1],2*x.ctx.shape[-1],arch)
            net.load_state_dict(torch.load(folder/f'fold{j}.pt',map_location='cpu',weights_only=True));net.eval();err=0.
            f=x.folds[j];start,stop=f['test_start_idx'],f['test_stop'];refs=p.loc[x.ids[start:stop],cols]
            with torch.inference_mode():
                for k in range(start,stop,512):
                    ix=np.arange(k,min(stop,k+512));changes,event=net(*x.input(ix,False));got=torch.column_stack([3.*changes.reshape(-1,6),event.sigmoid()]).numpy()
                    actual=refs.iloc[k-start:k-start+len(ix)].to_numpy();err=max(err,float(np.abs(got-actual).max()))
                    np.testing.assert_allclose(got,actual,atol=6e-6,rtol=3e-5)
            out.append(dict(arch=arch,fold=j,rows=stop-start,outputs=8,max_abs=err))
    pd.DataFrame(out).to_csv(HERE/'replay_checkpoints.csv',index=False)


def accounts():
    ids=pd.read_parquet(HERE/'issued_actions.parquet').set_index('origin_id',verify_integrity=True)
    labels=pd.read_parquet(CROSS/'labels.parquet',columns=['origin_id','follow_5','opp_5','exit_5'])
    held=pd.read_parquet(SIDE/'marks.parquet');d=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','side','signal_ns','priority','fold_id'])
    d=d[d.fold_id>=0].merge(labels,on='origin_id',validate='one_to_one').merge(held,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    ids=ids.loc[d.origin_id];np.testing.assert_array_equal(ids.fold_id,d.fold_id)
    policy=pd.read_csv(HERE/'accounts.csv');replayed=pd.read_parquet(HERE/'released_equal.parquet')
    t=d.signal_ns.to_numpy();end=d.exit_5.to_numpy();new=d.exit_inv.to_numpy();eff=np.maximum(np.where(end<0,t+901*10**9,end),np.where(new<0,t+901*10**9,new))
    ones=np.ones(len(t),bool)
    def calendar(act,ends):
        out=[];free=-1
        for j in np.flatnonzero(act):
            if t[j]>=free:
                out.append(j);free=ends[j] if ends[j]>=0 else t[j]+901*10**9
        return np.asarray(out,dtype=int)
    canonical=calendar(ones,eff);assert len(canonical)==12220
    checks=[]
    for arch in ['lstm','ssd']:
        p=pd.read_parquet(HERE/arch/'predictions.parquet').set_index('origin_id').loc[d.origin_id]
        priority=['inverse_original','inverse_own','wait']
        cash=np.column_stack([d.follow_5,d.opp_5,d.inverse,np.zeros(len(d))]);complete=np.isfinite(cash).all(1)
        for weights,(ls,gn) in {'equal':(1,1),'loss15':(1.5,1),'gain15':(1,1.5)}.items():
            val=np.column_stack([np.zeros(len(d)),*[ls*p[k+'_saved']+gn*p[k+'_gain'] for k in priority]])
            best=np.argmax(val[:,:3],axis=1);score=val[np.arange(len(d)),best]-val[:,3]
            for rule,target in [('voluntary',None),('past25',.25),('past50',.50)]:
                actions=ids[f'{arch}_{weights}_{rule}'].to_numpy()
                for fold in range(44):
                    current=d.fold_id.to_numpy()==fold;prev=canonical[(d.fold_id.to_numpy()[canonical]<fold)&(d.fold_id.to_numpy()[canonical]>=fold-8)]
                    thr=0 if target is None or not len(prev) else np.quantile(score[prev],1-target)
                    np.testing.assert_array_equal(actions[current],np.where(score[current]>=thr,best[current],3))
                chosen=cash[np.arange(len(d)),actions];ends=np.where(actions==2,new,end)
                for typ,take in [('reserved',canonical[actions[canonical]!=3]),('actual',calendar(actions!=3,ends))]:
                    raw=policy[(policy.model==arch)&(policy.weights==weights)&(policy.rule==rule)&(policy.account==typ)].iloc[0]
                    np.testing.assert_allclose(raw.net,np.nansum(chosen[take]),atol=1e-7);assert raw.known_active==np.isfinite(chosen[take]).sum()
                    if typ=='actual' and weights=='equal':np.testing.assert_array_equal(replayed[replayed.policy.eq(f'{arch}_{weights}_{rule}')].origin_id,d.origin_id.iloc[take])
                    if typ=='reserved':
                        known=canonical[complete[canonical]];c=chosen[known];f=cash[known,0]
                        sv=np.minimum(c,0)-np.minimum(f,0);gain=np.maximum(c,0)-np.maximum(f,0)
                        np.testing.assert_allclose([sv.sum(),gain.sum(),sv.sum()+gain.sum()],[raw.saved_loss,raw.gain_change,raw.delta_follow_same_free],atol=1e-7)
                    checks.append(dict(arch=arch,weights=weights,rule=rule,account=typ,active=len(take),net=raw.net))
    pd.DataFrame(checks).to_csv(HERE/'replayed_accounts.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);forecasts();accounts()
    print('Complete checkpoint, policy and account checks')
