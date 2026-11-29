"""Same independent signs and origins; each candidate side now uses its own opposing Re500 exit."""
import sys
import numpy as np
import pandas as pd
from fair_steps import HERE, PAIRS, base, day
from mirror_stats import block_weights, PRIOR
from rank_uncertainty import concordance


def simulate_inversions():
    d=pd.read_parquet(HERE/'paths.parquet');d=d[d.real_timer_f.notna()].copy()
    src=base.archive.replay.source_catalog();sess=pd.read_csv(base.OLD/'data/sessions.csv').set_index(['date','symbol'])
    cache=HERE/'own_sessions';cache.mkdir(exist_ok=True);out=[]
    for n,(date,g) in enumerate(d.groupby('date')):
        dest=cache/f'{date}.parquet'
        if dest.exists():batch=pd.read_parquet(dest)
        else:
            batch=day(date,g,src,sess,side_multiplier=-1)
            tmp=dest.with_suffix('.tmp.parquet');batch.to_parquet(tmp,index=False);tmp.replace(dest)
        assert len(batch)==len(g)*2*PAIRS and set(batch.origin_id)==set(g.origin_id)
        out.append(batch)
        if n%50==0:print(n+1,date,flush=True)
    inv=pd.concat(out,ignore_index=True).rename(columns={field:'own_inverse_'+field for field in [
        'f','i','timerf','timeri','duration','trigger']})
    f=pd.read_parquet(HERE/'fair_paths.parquet').merge(inv,on=['origin_id','draw','orientation'],validate='one_to_one')
    assert len(f)==16*len(d)
    np.testing.assert_array_equal(f.timerf,f.own_inverse_timeri);np.testing.assert_array_equal(f.timeri,f.own_inverse_timerf)
    f.to_parquet(HERE/'fair_own_paths.parquet',index=False)
    return f


def main():
    f=simulate_inversions();w=block_weights();summary=[];differences=[];saved={}
    for name,invert in [('shared','i'),('own','own_inverse_f')]:
        follow=f.f.to_numpy();opp=f[invert].to_numpy();hit=np.maximum(follow,opp)>=1
        y=follow[hit]>opp[hit];wk=f.loc[hit,'fold_id'].to_numpy(int);strict=hit&(follow!=opp)
        favorable_gross=(f.f-f.i).to_numpy()/2;favorable_cost=-(f.f+f.i).to_numpy()/2
        if name=='shared':opposite_gross=-favorable_gross;opposite_cost=favorable_cost
        else:
            opposite_gross=(f.own_inverse_f-f.own_inverse_i).to_numpy()/2
            opposite_cost=-(f.own_inverse_f+f.own_inverse_i).to_numpy()/2
        for model in PRIOR+['follow','inverse']:
            score=f[model].to_numpy() if model in PRIOR else np.full(len(f),float(model=='follow'))
            u,den=concordance(y.astype(int),score[hit],wk)
            auc=u.sum()/den.sum();auc_boot=np.einsum('bi,ij,bj->b',w,u,w,optimize=True)/np.einsum('bi,ij,bj->b',w,den,w,optimize=True)
            strict_y=(follow[strict]>opp[strict]).astype(int);u2,den2=concordance(strict_y,score[strict],f.loc[strict,'fold_id'].to_numpy(int))
            signal=score>=.5;net=np.where(signal,follow,opp)
            gross=np.where(signal,favorable_gross,opposite_gross);cost=np.where(signal,favorable_cost,opposite_cost)
            np.testing.assert_allclose(net,gross-cost,atol=5e-12)
            weekly=pd.DataFrame(dict(fold=f.fold_id,gross=gross/(2*PAIRS),net=net/(2*PAIRS))).groupby('fold').sum().reindex(range(44),fill_value=0)
            draw=w@weekly.to_numpy();gross_total=weekly.gross.sum();net_total=weekly.net.sum()
            al,ah=np.quantile(auc_boot,[.025,.975]);gl,gh=np.quantile(draw[:,0],[.025,.975]);nl,nh=np.quantile(draw[:,1],[.025,.975])
            summary.append(dict(clock=name,model=model,origins=f.origin_id.nunique(),paths=len(f),eligible=hit.sum(),
                ties_if_hit=int((hit&(follow==opp)).sum()),eligible_both_profitable=int(((follow>=1)&(opp>=1)).sum()),
                follow_frequency=y.mean(),auc=auc,auc_lo=al,auc_hi=ah,
                auc_without_ties=u2.sum()/den2.sum(),gross=gross_total,spread=cost.sum()/(2*PAIRS),net=net_total,
                gross_lo=gl,gross_hi=gh,net_lo=nl,net_hi=nh,mean_duration_follow=f.duration.mean(),
                mean_duration_inverse=f.duration.mean() if name=='shared' else f.own_inverse_duration.mean()))
            saved[name,model]=(auc,auc_boot,gross_total,draw[:,0],net_total,draw[:,1])
    for model in PRIOR+['follow','inverse']:
        a=saved['own',model];b=saved['shared',model];res=dict(model=model)
        for k,term in [(0,'auc'),(2,'gross'),(4,'net')]:
            lo,hi=np.quantile(a[k+1]-b[k+1],[.025,.975]);res.update({term:a[k]-b[k],term+'_lo':lo,term+'_hi':hi})
        differences.append(res)
    pd.DataFrame(summary).to_csv(HERE/'fair_own_clock.csv',index=False)
    pd.DataFrame(differences).to_csv(HERE/'fair_own_contrast.csv',index=False)
    print(pd.DataFrame(summary).query("model in ['ssd','lstm','geometry']")[['clock','model','auc','gross','net']].to_string(index=False))


if __name__=='__main__':main()
