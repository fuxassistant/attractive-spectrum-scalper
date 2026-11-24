"""Compare executable exit clocks, transparent historical priors and frozen weekly forecasts."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_models'))
import assess


def past_rates(d):
    names=['hit','ys','follow','opp']
    cells=['base','session_bucket','side','align']
    g=d.groupby(['fold_id',*cells],dropna=False)[names].agg(['sum','count'])
    parts=[]
    for j in range(44):
        now=d[d.fold_id==j];past=g[g.index.get_level_values('fold_id')<j]
        total=past.sum()
        mean=np.tile(np.array([total[(n,'sum')]/max(1,total[(n,'count')]) for n in names]),(len(now),1))
        for count in [1,2,3,4]:
            kk=cells[:count];by=past.groupby(level=kk).sum()
            idx=pd.MultiIndex.from_frame(now[kk]) if count>1 else pd.Index(now[kk[0]])
            m=by.reindex(idx).fillna(0.)
            nn=m.xs('count',axis=1,level=1).to_numpy();ss=m.xs('sum',axis=1,level=1).to_numpy()
            mean=(ss+64*mean)/(nn+64)
        parts.append(pd.DataFrame(mean,index=now.index,columns=['p_reach','p_follow','ev_follow','ev_invert']))
    return pd.concat(parts).sort_index()


def stats(prob,y):
    keep=np.isfinite(prob)&np.isfinite(y);p=prob[keep].clip(1e-7,1-1e-7);k=y[keep]
    return len(k),float(np.mean(k)),assess.evaluate.auc(k,p),float(np.mean((p-k)**2)),float(-np.mean(np.log(np.where(k>0,p,1-p))))


def main():
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','date','session_bucket','signal_ns','entry_ns',
        'scale','family','side','priority','fold_id','exit_ns','x_spread'])
    marks=pd.read_parquet(HERE/'labels.parquet')
    d=meta.merge(marks,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    d['base']='Re'+(100*d.scale).round().astype(int).astype(str)+'/'+d.family.astype(str).str[-1]
    outs=[];weeks=[];quality=[];geometries=[]
    for c in [2,5]:
        base=d.assign(follow=d[f'follow_{c}'],opp=d[f'opp_{c}'],exit_ns=d[f'exit_{c}'],align=d[f'alignment_{c}'])
        known=base.follow.notna();either=np.maximum(base.follow,base.opp)
        base['hit']=either.ge(1).where(known).astype(float)
        base['ys']=base.follow.gt(base.opp).where(known&either.ge(1)).astype(float)
        prior=past_rates(base)
        outer=base[base.fold_id.ge(0)].copy().join(prior)
        signal=outer.signal_ns.to_numpy();end=outer.exit_ns.to_numpy();ones=np.ones(len(outer),np.int8)
        slots=assess.admit(signal,end,ones);s=outer[slots]
        k=s[s.follow.notna()];dur=(k.exit_ns-k.entry_ns)/10**9
        mid=(k.follow-k.opp)/2;cost=-(k.follow+k.opp)/2
        geometries.append(dict(exit_re=c,slots=len(s),known=len(k),unknown=len(s)-len(k),median_s=dur.median(),
            mean_move_abs=mid.abs().mean(),mean_spread=cost.mean(),break_even_weighted=.5*(1+cost.sum()/mid.abs().sum()),
            dollar_possible=(np.maximum(k.follow,k.opp)>=1).mean(),both_money_negative=(np.maximum(k.follow,k.opp)<0).mean(),
            one_side_ex_post=np.maximum(k.follow,k.opp).sum(),agreement=s['align'].eq(1).mean(),unavailable=s['align'].eq(0).mean()))
        def test(model,mode,pred):
            use=(outer if pred is None else outer.drop(columns=['p_reach','p_follow','ev_follow','ev_invert']).join(pred,on='origin_id'))
            probs=use.p_follow.to_numpy();sigs=np.where(probs>=.5,1,-1)
            if mode=='rules':rules={'follow':ones,'invert':-ones,'trend_agrees':np.where(use['align'].eq(1),1,0)}
            else:rules={'side50':sigs,'side55':np.select([probs>=.55,probs<=.45],[1,-1],0),
                         'money':np.where(np.maximum(use.ev_follow,use.ev_invert)>0,np.where(use.ev_follow>use.ev_invert,1,-1),0),
                         'dollar_prob75':np.where(use.p_reach>=.75,sigs,0)}
            if mode!='rules':
                for p,y in [('p_reach','hit'),('p_follow','ys')]:
                    n,freq,a,b,ll=stats(use.loc[slots,p].to_numpy(),use.loc[slots,y].to_numpy())
                    quality.append(dict(exit_re=c,model=model,head=p,n=n,freq=freq,auc=a,brier=b,ll=ll))
            for name,acts in rules.items():
                for clock,mask in [('reserved',slots),('released',np.ones(len(use),bool))]:
                    week=assess.evaluate_account(use.loc[mask],acts[mask],model,name,clock,str(c),outs)
                    weeks.append(week)
        test('mechanical','rules',None)
        test('past_rate','model',None)
        for arch in ['lstm','ssd']:
            for target,path in [('old_price',RUN/'small_models/trained'/f'{arch}_fast'/'predictions.parquet'),
                                ('cash',HERE/'models'/f'{arch}_{c}'/'predictions.parquet')]:
                if not path.exists():continue
                p=pd.read_parquet(path,columns=['origin_id','p_reach','p_follow','ev_follow','ev_invert']).set_index('origin_id',verify_integrity=True)
                assert len(p)==len(outer) and len(outer.index)==outer.origin_id.nunique()
                test(arch+'_'+target,'model',p)
    pd.DataFrame(outs).to_csv(HERE/'accounts.csv',index=False)
    pd.DataFrame(quality).to_csv(HERE/'quality.csv',index=False)
    pd.DataFrame(geometries).to_csv(HERE/'geometry.csv',index=False)
    pd.concat(weeks,ignore_index=True).to_parquet(HERE/'weekly.parquet',index=False)
    print(pd.DataFrame(geometries).round(4).to_string(index=False),flush=True)


if __name__=='__main__':main()
