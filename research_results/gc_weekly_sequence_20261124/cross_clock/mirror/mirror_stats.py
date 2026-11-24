"""Frozen policy ranking, common-origin paired cash and weekly-block uncertainty."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CROSS=HERE.parent
sys.path.insert(0,str(CROSS))
from rank_uncertainty import concordance
from evaluate_clocks import assess

PRIOR=['lstm','ssd','geometry','analytic','analytic_spread','past_rate']


def add_analytical_priors(frame):
    if 'x_spread' not in frame:
        native=pd.read_parquet(CROSS.parent/'small_bricks/meta.parquet',columns=['origin_id','x_spread'])
        frame=frame.merge(native,on='origin_id',validate='one_to_one')
    active=frame.grid_init.to_numpy()
    upper=frame.loc[active,'dist_next_follow'].to_numpy()
    lower=frame.loc[active,'dist_next_reverse'].to_numpy()
    first=lower/(lower+upper)
    np.testing.assert_allclose(first*upper-(1-first)*lower,0.,atol=1e-12)
    for key,cost in [('analytic',0.),('analytic_spread',frame.loc[active,'x_spread'].to_numpy())]:
        # Round price fractions to integer nanodollars before classifying $1 exactly.
        u=np.rint(upper*1e9).astype('int64'); a=np.rint(lower*1e9).astype('int64')
        cut=np.rint((1+cost)*1e9).astype('int64');step=5*10**9
        min_pos=np.maximum(0,-np.floor_divide(-(cut-u+2*step),step))
        last_neg=np.floor_divide(-cut-u+2*step,step)
        pwin=first*(2/3)**min_pos
        ploss=(1-first)*(a>=cut)+first*(1-(2/3)**np.maximum(0,last_neg+1))
        score=np.full(len(frame),.5);score[active]=pwin/(pwin+ploss)
        frame[key]=score
    return frame


def block_weights():
    rng=np.random.default_rng(20261124)
    starts=rng.integers(44,size=(3000,11))
    selections=((starts[:,:,None]+np.arange(4))%44).reshape(-1,44)
    return np.stack([(selections==k).sum(axis=1) for k in range(44)],axis=1)


def measure(frame,cohort,weights,branches=1):
    nslots=frame.origin_id.nunique()
    g=frame[frame.f.notna()&frame.i.notna()].copy()
    eligible=np.maximum(g.f,g.i)>=1
    k=g[eligible]
    f=g.f.to_numpy();i=g.i.to_numpy()
    y=(k.f>k.i).to_numpy(int); wk=k.fold_id.to_numpy(int)
    results=[];draws={}
    for model in PRIOR+['follow','inverse']:
        if model in ('follow','inverse'):
            score=np.full(len(g),float(model=='follow'));p=score[eligible]
        else:score=g[model].to_numpy();p=k[model].to_numpy()
        u,den=concordance(y,p,wk)
        sample_auc=np.einsum('bi,ij,bj->b',weights,u,weights,optimize=True)/np.einsum('bi,ij,bj->b',weights,den,weights,optimize=True)
        auc=u.sum()/den.sum();auc_lo,auc_hi=np.quantile(sample_auc,[.025,.975])
        side=np.where(score>=.5,1,-1)
        gross=side*(f-i)/2;cost=-(f+i)/2;net=gross-cost
        weekly=g.assign(net=net/branches,gross=gross/branches).groupby('fold_id')[['net','gross']].sum().reindex(range(44),fill_value=0)
        sim=weights@weekly.to_numpy()
        lown,highn=np.quantile(sim[:,0],[.025,.975]); lowg,highg=np.quantile(sim[:,1],[.025,.975])
        row=dict(cohort=cohort,model=model,origin_slots=nslots,known_outcomes=len(g),weighted_known=len(g)/branches,
            eligible_outcomes=len(k),weighted_eligible=len(k)/branches,either_dollar_share=eligible.mean(),
            favorable_if_eligible=y.mean(),auc=auc,auc_lo=auc_lo,auc_hi=auc_hi,
            gross=gross.sum()/branches,spread=cost.sum()/branches,net=net.sum()/branches,
            net_lo=lown,net_hi=highn,gross_lo=lowg,gross_hi=highg,net_per=net.mean(),
            weighted_cash_accuracy=.5*(1+gross.sum()/np.abs(gross).sum()),
            breakeven_cash_accuracy=.5*(1+cost.sum()/np.abs(gross).sum()),
            applied_follow=np.mean(side==1))
        results.append(row)
        draws[model]=(auc,sample_auc,row['net'],sim[:,0],row['gross'],sim[:,1])
    return results,draws


def branch(df,stem,mode='coarse'):
    suffix=('follow','opp') if mode=='coarse' else ('timer_f','timer_i')
    a,b=[stem+'_'+x for x in suffix]
    return df[['origin_id','fold_id',*PRIOR,a,b]].rename(columns={a:'f',b:'i'})


def main():
    raw=add_analytical_priors(pd.read_parquet(HERE/'paths.parquet'))
    known=raw.real_follow.notna() & raw.mirror_follow.notna()
    timeproof=raw.real_timer_f.notna()
    assert not (timeproof&~known).any()
    supports=[dict(real_known=str(r),mirror_known=str(m),n=int(c)) for (r,m),c in raw.groupby(
        [raw.real_follow.notna(),raw.mirror_follow.notna()]).size().items()]
    pd.DataFrame(supports).to_csv(HERE/'support.csv',index=False)
    co={}
    for naming,mask,mode in [('all',np.ones(len(raw),bool),'coarse'),('complete',known,'coarse'),
                             ('full_timer_coarse',timeproof,'coarse'),('full_timer',timeproof,'timer')]:
        aa,bb=[branch(raw.loc[mask],s,mode) for s in ('real','mirror')]
        co[naming+'_real']=(aa,1);co[naming+'_mirror']=(bb,1)
        if naming!='all':co[naming+'_pair']=(pd.concat([aa,bb],ignore_index=True),2)
    a,b=[branch(raw[known],s) for s in ('real','mirror')]
    ok=(np.maximum(a.f,a.i)>=1) & (np.maximum(b.f,b.i)>=1)
    co['both_material_real']=(a[ok],1)
    co['both_material_pair']=(pd.concat([a[ok],b[ok]],ignore_index=True),2)
    weights=block_weights();outputs=[];samples={}
    for name,(data,n) in co.items():
        rows,draw=measure(data,name,weights,n);outputs.extend(rows);samples[name]=draw
    by=pd.DataFrame(outputs)
    actual=by[by.cohort.eq('all_real')].set_index('model')
    target=pd.read_csv(CROSS/'quality.csv').query("exit_re==5 and head=='p_follow'").set_index('model')
    for model,orig in [('lstm','lstm_cash'),('ssd','ssd_cash'),('past_rate','past_rate')]:
        np.testing.assert_allclose(actual.at[model,'auc'],target.at[orig,'auc'],atol=1e-12)
    pair=by[by.cohort.eq('full_timer_pair')]
    np.testing.assert_allclose(pair.auc,.5,atol=1e-12)
    np.testing.assert_allclose(pair.gross,0.,atol=1e-8)
    by.to_csv(HERE/'outcomes.csv',index=False)
    effects=[]
    for left,right in [('complete_real','complete_pair'),('full_timer_coarse_real','full_timer_coarse_pair'),
                       ('both_material_real','both_material_pair'),('full_timer_coarse_pair','full_timer_pair')]:
        for model in PRIOR+['follow','inverse']:
            a=samples[left][model];b=samples[right][model]
            record=dict(left=left,right=right,model=model)
            for i,key in [(0,'auc'),(2,'net'),(4,'gross')]:
                lo,hi=np.quantile(a[i+1]-b[i+1],[.025,.975])
                record.update({key:a[i]-b[i],key+'_lo':lo,key+'_hi':hi})
            effects.append(record)
    pd.DataFrame(effects).to_csv(HERE/'paired.csv',index=False)
    print(by[by.model.isin(['lstm','ssd','geometry'])&by.cohort.isin(['all_real','complete_real','complete_pair','full_timer_pair'])]
        [['cohort','model','weighted_known','weighted_eligible','auc','gross','net']].to_string(index=False))


if __name__=='__main__':main()
