"""Independent single-account and target comparison, no use of the reference evaluator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

HERE=Path(__file__).resolve().parent
CROSS=HERE.parent
RUN=CROSS.parent
NS=10**9


def reserve(signal,exit_time,chosen):
    open_again=-1;ids=[]
    for j in np.flatnonzero(chosen):
        if signal[j]>=open_again:
            ids.append(j)
            open_again=int(exit_time[j]) if exit_time[j]>=0 else int(signal[j])+901*NS
    return np.asarray(ids,dtype=int)


def load():
    m=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','fold_id','signal_ns','entry_ns','priority','side','support_end_ns','symbol','date','utc_date','segment_start','epoch'])
    base=pd.read_parquet(CROSS/'labels.parquet')
    timer=pd.read_parquet(CROSS/'timer_full.parquet')
    for other in (base,timer):np.testing.assert_array_equal(m.origin_id,other.origin_id)
    z=m.join(base.set_index('origin_id'),on='origin_id').join(timer.set_index('origin_id'),on='origin_id')
    np.testing.assert_array_equal(z.signal_ns+100_000_000,z.entry_ns)
    t=z.entry_ns+900_100_000_000
    np.testing.assert_array_equal(z.timer_known,t<=z.support_end_ns)
    np.testing.assert_array_equal(z.timer_known,z.timer_f.notna()&z.timer_i.notna())
    reverse=z.reverse_5.ge(0)&z.reverse_5.lt(z.entry_ns+900*NS)
    chosen_time=np.where(reverse,np.maximum(z.reverse_5,z.entry_ns)+100_000_000,t)
    expect=np.where(chosen_time<=z.support_end_ns,chosen_time,-1)
    np.testing.assert_array_equal(expect,z.exit_5)
    known=z.exit_5.ge(0)
    np.testing.assert_array_equal(known,z.follow_5.notna()&z.opp_5.notna())
    np.testing.assert_array_equal(reverse[known],z.trigger_5[known].astype(bool))
    same=known & ~reverse
    np.testing.assert_allclose(z.loc[same,['follow_5','opp_5']],z.loc[same,['timer_f','timer_i']],atol=1e-7)
    assert not (z.timer_known & ~known).any()
    folds=json.loads((RUN/'small_bricks/folds.json').read_text())
    for fold in folds:
        st=fold['train_stop'];first=z.signal_ns.iat[fold['test_start_idx']]
        assert max(z.exit_5.iloc[:st].max(),t.iloc[:st].max())<first
    o=z[z.fold_id.ge(0)].sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    o['timer_exit']=np.where(o.timer_known,o.entry_ns+900_100_000_000,-1)
    return z,o


def main():
    z,d=load();mask=np.ones(len(d),bool);signal=d.signal_ns.to_numpy();l=d.exit_5.to_numpy();t=d.timer_exit.to_numpy()
    large=reserve(signal,l,mask);timed=reserve(signal,t,mask)
    cohort=np.zeros(len(d),bool);cohort[large]=True
    common=cohort&d.timer_known&d.exit_5.ge(0)
    double=common&(np.maximum(d.follow_5,d.opp_5)>=1.)&(np.maximum(d.timer_f,d.timer_i)>=1.)
    known_ids=pd.read_parquet(CROSS/'timer_marks.parquet',columns=['origin_id']).origin_id.to_numpy()
    np.testing.assert_array_equal(np.sort(d.origin_id.iloc[large]),np.sort(known_ids))
    counts=dict(all_rows=len(z),oof=len(d),weeks=d.fold_id.nunique(),large_slots=len(large),timer_slots=len(timed),
        matched=int(common.sum()),both_material=int(double.sum()),large_known_on_large_slots=int(d.exit_5.iloc[large].ge(0).sum()),
        timer_known_on_timer_slots=int(d.timer_known.iloc[timed].sum()),all_timer_unknown=int((~z.timer_known).sum()),
        all_coarse_unknown=int(z.exit_5.lt(0).sum()),both_censored_on_large_slots=int(d.exit_5.iloc[large].lt(0).sum()),
        common_early=int((common&d.trigger_5.eq(1)).sum()),common_same_end=int((common&d.trigger_5.eq(0)).sum()),
        matured_folds=44)
    (HERE/'cohorts.json').write_text(json.dumps(counts,indent=2),encoding='utf-8')
    scores=[];nets=[];weeks=[]
    for arch in ['lstm','ssd']:
        for mode in ['5','5_hidden_large','timer']:
            pred=pd.read_parquet(CROSS/'models'/f'{arch}_{mode}'/'predictions.parquet').set_index('origin_id',verify_integrity=True)
            p=pred.loc[d.origin_id]
            np.testing.assert_array_equal(p.fold_id,d.fold_id)
            assert p.shape[0]==len(d)==len(pred) and np.isfinite(p).all().all()
            prob=p.p_follow.to_numpy();fit=p.p_reach.to_numpy()
            for name,side_a,side_b,exit_t in [('large',d.follow_5.to_numpy(),d.opp_5.to_numpy(),l),('timer',d.timer_f.to_numpy(),d.timer_i.to_numpy(),t)]:
                y_any=(np.maximum(side_a,side_b)>=1).astype(int);y=(side_a>side_b).astype(int)
                rowco=np.full(len(d),False);rowco[large if name=='large' else timed]=True
                for set_name, subset in [('same_clock',common),('opportunity_both',double),('own_clock',rowco)]:
                    ok=np.asarray(subset)&np.isfinite(side_a)&np.isfinite(side_b);hit=ok&(y_any==1)
                    gain=np.where(prob>=.5,side_a,side_b)
                    scores.append(dict(arch=arch,mode=mode,target=name,cohort=set_name,known=int(ok.sum()),eligible=int(hit.sum()),
                        opportunity_auc=roc_auc_score(y_any[ok],fit[ok]) if len(np.unique(y_any[ok]))>1 else np.nan,
                        side_auc=roc_auc_score(y[hit],prob[hit]),side_ll=log_loss(y[hit],prob[hit].astype(float)),
                        net=gain[ok].sum(),always_inverse=side_b[ok].sum()))
                    if set_name=='opportunity_both':
                        for fold in range(44):
                            maskf=hit&d.fold_id.eq(fold).to_numpy()
                            weeks.append(dict(arch=arch,mode=mode,target=name,fold=fold,
                                auc=roc_auc_score(y[maskf],prob[maskf]),ll=log_loss(y[maskf],prob[maskf].astype(float))))
                for rule,act in [('side50',np.where(prob>=.5,1,-1)),('side55',np.where(prob>=.55,1,np.where(prob<=.45,-1,0))),
                                 ('money',np.where(np.maximum(p.ev_follow,p.ev_invert)>0,np.where(p.ev_follow>=p.ev_invert,1,-1),0))]:
                    idx=reserve(signal,exit_t,act!=0);known=np.isfinite(side_a[idx])&np.isfinite(side_b[idx])
                    vals=np.where(act[idx]>0,side_a[idx],side_b[idx])[known]
                    nets.append(dict(model=arch+'_'+mode,target=name,rule=rule,requested=np.count_nonzero(act),admitted=len(idx),
                                     known=int(known.sum()),unknown=int((~known).sum()),net=float(vals.sum())))
    s=pd.DataFrame(scores);s.to_csv(HERE/'metrics.csv',index=False)
    n=pd.DataFrame(nets);n.to_csv(HERE/'accounts.csv',index=False)
    w=pd.DataFrame(weeks);w.to_csv(HERE/'weekly.csv',index=False)
    reference=CROSS/'teacher_matrix.csv'
    matched=None
    if reference.exists():
        gold=pd.read_csv(reference)
        mapping={'5':'full','5_hidden_large':'hidden_large','timer':'timer_trained'}
        q=s.assign(mode=s['mode'].map(mapping)).merge(gold,on=['arch','mode','target','cohort'],validate='one_to_one')
        for field in ['known','eligible','side_auc','side_ll','net','always_inverse','opportunity_auc']:
            np.testing.assert_allclose(q[field+'_x'],q[field+'_y'],equal_nan=True,rtol=1e-6,atol=5e-6)
        gold=pd.read_csv(CROSS/'timer_accounts.csv')
        n1=n[n.target.eq('timer')].copy()
        n1['model']=n1.model.str.removesuffix('_5').map(lambda x: x.replace('_5_hidden_large','_hidden_large').replace('_timer','_timer_trained') if '_' in x else x+'_full')
        b=n1.merge(gold,on=['model','rule'],validate='one_to_one')
        assert len(b)==len(n1)
        for field in ['requested','admitted','known','unknown','net']:
            np.testing.assert_allclose(b[field+'_x'],b[field+'_y'],atol=1e-6)
        matched=dict(score_rows=len(q),account_rows=len(b))
    (HERE/'economic_verification.json').write_text(json.dumps(dict(**counts,reference_crosscheck=matched),indent=2))
    print(counts,matched)


if __name__=='__main__':main()
