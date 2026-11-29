"""Paired four-week uncertainty for pooled AUC, including shifts between the 44 weeks."""
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_clocks import HERE,RUN,past_rates,assess


def concordance(y,score,fold):
    pos=y==1;neg=y==0
    numerator=np.zeros((44,44));den=np.outer(np.bincount(fold[pos],minlength=44),np.bincount(fold[neg],minlength=44))
    for col in range(44):
        group=np.sort(score[neg&(fold==col)])
        above=(group.searchsorted(score[pos],'left')+group.searchsorted(score[pos],'right'))*.5
        numerator[:,col]=np.bincount(fold[pos],weights=above,minlength=44)
    ordinary=assess.evaluate.auc(y,score)
    np.testing.assert_allclose(numerator.sum()/den.sum(),ordinary,atol=1e-12)
    return numerator,den


def main():
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','signal_ns','scale','side','family','priority','session_bucket','fold_id'])
    marks=pd.read_parquet(HERE/'labels.parquet',columns=['origin_id','follow_5','opp_5','exit_5','alignment_5'])
    d=meta.merge(marks,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    d=d.rename(columns={'follow_5':'follow','opp_5':'opp','exit_5':'exit_ns','alignment_5':'align'})
    d['base']='Re'+(100*d.scale).astype(int).astype(str)+'/'+d.family.str[-1]
    d['hit']=(np.maximum(d.follow,d.opp)>=1).where(d.follow.notna()).astype(float)
    d['ys']=d.follow.gt(d.opp).where(d.hit.eq(1)).astype(float)
    d=d.join(past_rates(d).rename(columns={'p_follow':'prior'}))
    d=d[d.fold_id.ge(0)]
    d=d[assess.admit(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),np.ones(len(d),np.int8))].copy()
    for name in ['lstm','ssd']:
        p=pd.read_parquet(HERE/'models'/f'{name}_5'/'predictions.parquet',columns=['origin_id','p_follow']).set_index('origin_id')
        d[name]=d.origin_id.map(p.p_follow)
    h=d[d.ys.notna()];y=h.ys.to_numpy();wk=h.fold_id.to_numpy(int)
    rng=np.random.default_rng(23288);starts=rng.integers(44,size=(3000,11))
    indexes=((starts[:,:,None]+np.arange(4))%44).reshape(-1,44)
    weights=np.stack([(indexes==j).sum(axis=1) for j in range(44)],axis=1)
    tables={};records=[]
    for name in ['prior','lstm','ssd']:
        score=h[name].to_numpy();num,den=concordance(y,score,wk)
        sampling=np.einsum('bi,ij,bj->b',weights,num,weights,optimize=True)/np.einsum('bi,ij,bj->b',weights,den,weights,optimize=True)
        tables[name]=(num.sum()/den.sum(),sampling)
        act=d[name]>=.5
        money=np.where(act,d.follow,d.opp)
        paired=pd.Series(np.where(d.opp.notna(),money-d.opp,0),index=d.index).groupby(d.fold_id).sum()
        lo,hi=assess.evaluate.ci(paired)
        records.append(dict(model=name,versus='constant_inverse_cash',metric='money',n=d.opp.count(),estimate=paired.sum(),lo=lo,hi=hi))
    for name in ['prior','lstm','ssd']:
        val,b=tables[name];lo,hi=np.quantile(b,[.025,.975])
        records.append(dict(model=name,versus='absolute',metric='auc',n=len(y),estimate=val,lo=lo,hi=hi))
        if name!='prior':
            base,bs=tables['prior'];lo,hi=np.quantile(b-bs,[.025,.975])
            records.append(dict(model=name,versus='prior',metric='delta_auc',n=len(y),estimate=val-base,lo=lo,hi=hi))
    out=pd.DataFrame(records);out.to_csv(HERE/'rank_uncertainty.csv',index=False)
    print(out.round(5).to_string(index=False))


if __name__=='__main__':main()
