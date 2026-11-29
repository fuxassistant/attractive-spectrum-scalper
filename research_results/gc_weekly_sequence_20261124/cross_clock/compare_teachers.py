"""Matched teacher and input ablations, including actual turnover under a time-only exit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_models'))
import assess


def main():
    m=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','signal_ns','entry_ns','date','session_bucket',
                         'side','scale','family','priority','fold_id'])
    coarse=pd.read_parquet(HERE/'labels.parquet',columns=['origin_id','follow_5','opp_5','exit_5'])
    t=pd.read_parquet(HERE/'timer_full.parquet')
    d=m[m.fold_id.ge(0)].merge(coarse,on='origin_id',validate='one_to_one').merge(t,on='origin_id',validate='one_to_one')
    d=d.sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    d['base']='Re'+(100*d.scale).astype(int).astype(str)+'/'+d.family.str[-1]
    d['timed_end']=np.where(d.timer_known,d.entry_ns+900_100_000_000,-1)
    ones=np.ones(len(d),np.int8)
    large=assess.admit(d.signal_ns.to_numpy(),d.exit_5.to_numpy(),ones)
    timed=assess.admit(d.signal_ns.to_numpy(),d.timed_end.to_numpy(),ones)
    matched=d.follow_5.notna()&d.timer_known&large
    double=np.maximum(d.follow_5,d.opp_5).ge(1)&np.maximum(d.timer_f,d.timer_i).ge(1)&matched
    outs=[];accounts=[];folds=[]
    for arch in ['lstm','ssd']:
        for mode,suffix in [('full','5'),('hidden_large','5_hidden_large'),('timer_trained','timer')]:
            pred=pd.read_parquet(HERE/'models'/f'{arch}_{suffix}'/'predictions.parquet').set_index('origin_id')
            z=d.join(pred[['p_follow','p_reach','ev_follow','ev_invert']],on='origin_id')
            assert z.p_follow.notna().all()
            for target,f,i in [('large','follow_5','opp_5'),('timer','timer_f','timer_i')]:
                for cohort,mask in [('same_clock',matched),('opportunity_both',double),('own_clock',large if target=='large' else timed)]:
                    sub=z[mask&z[f].notna()].copy();u=sub[(np.maximum(sub[f],sub[i])>=1)].copy()
                    y=(u[f]>u[i]).astype(float);p=u.p_follow.clip(1e-7,1-1e-7)
                    logloss=-np.log(np.where(y>0,p,1-p))
                    y_any=(np.maximum(sub[f],sub[i])>=1).astype(float)
                    net=np.where(sub.p_follow>=.5,sub[f],sub[i])
                    outs.append(dict(arch=arch,mode=mode,target=target,cohort=cohort,known=len(sub),eligible=len(u),
                        side_auc=assess.evaluate.auc(y.to_numpy(),p.to_numpy()),side_ll=logloss.mean(),
                        opportunity_auc=assess.evaluate.auc(y_any.to_numpy(),sub.p_reach.to_numpy()) if y_any.nunique()>1 else np.nan,
                        net=net.sum(),always_inverse=sub[i].sum()))
                    if cohort=='opportunity_both':
                        for fid,h in u.assign(y=y,ll=logloss).groupby('fold_id'):
                            folds.append(dict(arch=arch,mode=mode,target=target,fold=fid,n=len(h),ll=h.ll.mean(),
                                auc=assess.evaluate.auc(h.y.to_numpy(),h.p_follow.to_numpy())))
            zz=z.assign(follow=z.timer_f,opp=z.timer_i,exit_ns=z.timed_end)
            direction=np.where(z.p_follow>=.5,1,-1)
            for rule,act in [('side50',direction),('side55',np.select([z.p_follow>=.55,z.p_follow<=.45],[1,-1],0)),
                             ('money',np.where(np.maximum(z.ev_follow,z.ev_invert)>0,np.where(z.ev_follow>=z.ev_invert,1,-1),0))]:
                assess.evaluate_account(zz,act,arch+'_'+mode,rule,'released','15min',accounts)
    w=pd.DataFrame(folds);pairs=[]
    for (arch,target),g in w.groupby(['arch','target']):
        for metric in ['auc','ll']:
            mat=g.pivot(index='fold',columns='mode',values=metric)
            for mode in ['hidden_large','timer_trained']:
                diff=mat[mode]-mat.full
                lo,hi=assess.evaluate.ci(diff)
                pairs.append(dict(arch=arch,target=target,change=mode,metric=metric,delta_week=diff.mean(),lo=lo/44,hi=hi/44))
    pd.DataFrame(outs).to_csv(HERE/'teacher_matrix.csv',index=False)
    pd.DataFrame(accounts).to_csv(HERE/'timer_accounts.csv',index=False)
    pd.DataFrame(pairs).to_csv(HERE/'teacher_pairs.csv',index=False)
    w.to_csv(HERE/'teacher_weeks.csv',index=False)
    print(pd.DataFrame(outs).query("cohort=='opportunity_both'")[['arch','mode','target','eligible','side_auc','side_ll']].round(5).to_string(index=False))


if __name__=='__main__':main()
