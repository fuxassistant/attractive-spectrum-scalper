"""Incremental 30s forecast value of return, path, trade effort and native brick normalization."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT,NS
from .effort_data import EFFORT,DATA,WINDOWS
from .event_models import GEOM,TIERS,read
from .models import encode,forecasts,partition,TRAIN_END
from .micro_labels import MICRO
from .risk_paths import RISK
from .attribution import interval
from .evaluate import ledger
from .event_eval import hash_coin,expand


def features():
    def fields(prefix,keys):return [f'{prefix}{w}_{k}' for w in WINDOWS for k in keys]
    base=GEOM+['updates5']+fields('w',['net','range','flips','pace','spread_mean','spread_churn'])+fields('e',['abs_net','travel','log_bricks'])
    volume=fields('w',['contracts','prints']);path=fields('w',['efficiency'])+fields('e',['abs_eff'])
    impact=fields('w',['impact'])+fields('e',['abs_impact']);per_contract=fields('e',['per_contract','abs_per_contract','travel_per_contract'])
    per_group=fields('w',['activity']);per_brick=fields('e',['log_per_brick'])+['e15_relative_brick_cost','e60_relative_brick_cost']
    signed=fields('w',['signed','gap_to_print']);all_effort=volume+path+impact+per_contract+per_brick+signed
    return {'price':base,'path_eff':base+path,'contracts_only':base+fields('w',['contracts']),'prints_only':base+fields('w',['prints']),
            'volume':base+volume,'impact_sqrt':base+impact,'per_contract':base+per_contract,
            'per_group':base+per_group,'per_brick':base+per_brick,'vol_impact':base+volume+impact,
            'per_actual_brick_plain':base+fields('e',['log_per_brick']),
            'vol_net_per_contract':base+volume+fields('e',['per_contract','abs_per_contract']),
            'vol_travel_per_contract':base+volume+fields('e',['travel_per_contract']),
            'vol_per_contract':base+volume+per_contract,'vol_per_brick':base+volume+per_brick,
            'vol_signed':base+volume+signed,'effort_full':base+all_effort,'previous_full':TIERS['full']}


def assemble():
    f=read();files=sorted(DATA.glob('*.parquet'));assert len(files)==f.date.nunique()==242
    for place,cols in [(DATA,None),(MICRO,['uid','t30_first05','t30_swing','t30_with','t30_against']),(RISK,['uid','with_30s_mae','against_30s_mae'])]:
        q=pd.concat([pd.read_parquet(p,columns=cols) for p in sorted(place.glob('*.parquet'))],ignore_index=True)
        assert set(q.uid)==set(f.uid);f=f.merge(q,on='uid',validate='1:1')
    f['split']=f.date.map(partition);cl=f.date.map({d:pd.Timestamp(d+' 16:00',tz='Europe/London').value for d in f.date.unique()})
    f['phase']=np.where(f.nyhour<8+1/3,'London',np.where(f.decision_ns<cl,'Overlap','NY'))
    return f


def fit(f,tiers):
    side=f.t30_first05
    targets={'reach':side.abs(),'sign':side.gt(0).astype(float).where(side.notna()&(side!=0)),
             'swing':np.log1p(f.t30_swing),'risk_with':np.log1p(f.with_30s_mae),'risk_against':np.log1p(f.against_30s_mae),
             'cash_with':f.t30_with,'cash_against':f.t30_against}
    pred={};keep=f.date.ge(TRAIN_END).to_numpy()
    for i,(name,cols) in enumerate(tiers.items()):
        assert len(set(cols))==len(cols);x=encode(f,cols)
        for key,y in targets.items():
            trained=y.clip(-25.,25.) if key.startswith('cash_') else y
            p=forecasts(x,f,trained.to_numpy())[keep];pred[name,key]=np.clip(p,0,1) if key in ('reach','sign') else p
        print('effort',i+1,name,flush=True)
    return {k:v[keep].to_numpy() for k,v in targets.items()},pred


def calibrated(g,y,pred,tiers,key):
    q=.8;phases=g.phase.to_numpy();dates=g.date.to_numpy();days=np.unique(dates);tier_names=list(tiers)
    p=np.column_stack([pred[k,key][:,1] for k in tier_names]);quant=np.full_like(p,np.nan);session=np.full(len(g),np.nan)
    for i,day in enumerate(days):
        if i<15:continue
        before=(dates<day)&(dates>=days[max(0,i-40)])&np.isfinite(y)
        for ph in ('London','Overlap','NY'):
            h=before&(phases==ph);at=(dates==day)&(phases==ph)
            if h.sum()<80 or not at.any():continue
            off=np.quantile(y[h,None]-p[h],q,axis=0);quant[at]=np.maximum(0.,np.expm1(p[at]+off));session[at]=np.quantile(np.expm1(y[h]),q)
    return {**dict(zip(tier_names,quant.T)),'phase_only':session}


def append_scores(scores,pairs,g,losses,tag,preds,y):
    week=pd.to_datetime(g.date).dt.to_period('W').astype(str);regions=g.split.to_numpy()
    for s in ('cal','test','sep'):
        for tier,loss in losses.items():
            keep=(regions==s)&np.isfinite(loss);vals=preds[tier][keep];truth=y[keep]
            if not len(vals):continue
            d=dict(**tag,split=s,tier=tier,n=len(vals),loss=float(np.mean(loss[keep])),mean_prediction=vals.mean(),observed=truth.mean(),
                   rank=spearmanr(vals,truth).statistic if np.unique(vals).size>1 else np.nan)
            if tag['target'].startswith('q80'):d['coverage']=np.mean(truth<=vals+1e-8)
            elif tag['target']=='sign':d['correct']=np.mean((vals>=.5)==truth)
            scores.append(d)
            for reference in ('price','volume','per_group'):
                v=losses[reference]-loss;k=(regions==s)&np.isfinite(v)
                grp=pd.Series(v[k]).groupby(week[k].to_numpy()).mean();lo,hi,mn,mx=interval(grp)
                pairs.append(dict(**tag,split=s,tier=tier,reference=reference,n=k.sum(),weeks=len(grp),mean_event=np.mean(v[k]),mean_week=grp.mean(),
                                  lo=lo,hi=hi,loo_min=mn,loo_max=mx))


def run():
    f=assemble();tiers=features();targets,pred=fit(f,tiers);g=f[f.date>=TRAIN_END].reset_index(drop=True)
    scores=[];pairs=[];account=[];week_rows=[];vals={}
    for key,y in targets.items():
        for j,cadence in enumerate(('frozen','day','week')):
            ps={k:pred[k,key][:,j] for k in tiers};loss={k:((p-y)**2 if key in ('reach','sign') else np.abs(p-y)) for k,p in ps.items()}
            append_scores(scores,pairs,g,loss,dict(target=key,cadence=cadence),ps,y)
        if key in ('risk_with','risk_against'):
            ps=calibrated(g,y,pred,tiers,key);truth=np.expm1(y);loss={}
            for k,p in ps.items():
                delta=truth-p;loss[k]=np.maximum(.8*delta,-.2*delta)
            append_scores(scores,pairs,g,loss,dict(target='q80_'+key,cadence='day'),ps,truth)
            vals[key]=ps
    g0=g[['uid','date','decision_ns']].copy();g0['release']=g0.decision_ns+30*NS+NS//10;dates=np.unique(g.date);t=g.decision_ns.to_numpy()
    parents=hash_coin(t,399)&hash_coin(t,718);y0=g.t30_with.to_numpy();y1=g.t30_against.to_numpy();valid=np.isfinite(y0)&np.isfinite(y1)
    for tier in tiers:
        a=pred[tier,'cash_with'][:,1];b=pred[tier,'cash_against'][:,1];direction=a>=b
        for name,side,allowed in [('matched',direction,parents),('matched_sign',pred[tier,'sign'][:,1]>=.5,parents),('value',direction,np.maximum(a,b)>0)]:
            g0['cash']=np.where(valid,np.where(side,y0,y1),np.nan);d,tr=ledger(g0,allowed.astype(float),'cash','release',dates)
            d['split']=d.date.map(partition);tr['split']=tr.date.map(partition)
            rr,ww=expand(d,tr,dict(tier=tier,policy=name));account.extend(rr);week_rows.extend(ww)
    for name,side in [('always_with',np.full(len(g),True)),('always_against',np.full(len(g),False)),('coin',hash_coin(t,987)),('wait',np.full(len(g),True))]:
        g0['cash']=np.where(valid,np.where(side,y0,y1),np.nan);d,tr=ledger(g0,(parents&(name!='wait')).astype(float),'cash','release',dates)
        d['split']=d.date.map(partition);tr['split']=tr.date.map(partition)
        rr,ww=expand(d,tr,dict(tier=name,policy='matched'));account.extend(rr);week_rows.extend(ww)
    pd.DataFrame(scores).to_csv(EFFORT/'scores.csv',index=False);pd.DataFrame(pairs).to_csv(EFFORT/'paired_weeks.csv',index=False)
    pd.DataFrame(account).to_csv(EFFORT/'accounts.csv',index=False);pd.concat(week_rows).to_csv(EFFORT/'weeks.csv',index=False)
    stats=[]
    for split,h in f.groupby('split'):
        for w in WINDOWS:
            v=h[f'e{w}_volume'];groups=h[f'e{w}_groups'];br=h[f'e{w}_bricks'];raw=h[f'e{w}_contracts_per_brick'];grp=h[f'e{w}_contracts_per_group']
            stats.append(dict(split=split,window=w,n=len(h),empty_prints=sum(v==0),multiple_events=sum(br>groups),pct_multiple=(br>groups).mean(),
                 median_volume=v.median(),median_groups=groups.median(),median_bricks=br.median(),q25_cost=raw.quantile(.25),median_cost=raw.median(),q75_cost=raw.quantile(.75),
                 group_cost=grp.median(),q99_groups_over_bricks=(br/groups).quantile(.99),max_groups_over_bricks=(br/groups).max(),
                 median_abs_impact=h[f'e{w}_abs_impact'].median(),median_abs_per_contract=h[f'e{w}_abs_per_contract'].median()))
    pd.DataFrame(stats).to_csv(EFFORT/'feature_ranges.csv',index=False)
    sample=g[['uid','date','decision_ns','phase']].copy()
    for tier in tiers:
        for key in ('sign','swing','cash_with','cash_against'):sample[tier+'_'+key]=pred[tier,key][:,1]
        sample[tier+'_q80']=vals['risk_with'][tier]
    sample.to_parquet(EFFORT/'predictions.parquet',index=False,compression='zstd')


if __name__=='__main__':
    with threadpool_limits(1):run()
