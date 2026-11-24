"""Conditional concordance among distinct decision origins and path-pair outcome composition."""
import numpy as np
import pandas as pd
from mirror_stats import HERE,PRIOR,add_analytical_priors,branch


def matched_auc(data,keys):
    pairs=[]
    for score in PRIOR:
        h=data.copy();g=h.groupby(keys,sort=False,dropna=False)
        h['rank']=g[score].rank(method='average')
        h['num']=h['rank']*h.y
        grp=h.groupby(keys,sort=False,dropna=False).agg(n=('y','size'),a=('y','sum'),r=('num','sum'))
        wins=(grp.r-grp.a*(grp.a+1)/2).sum();poss=(grp.a*(grp.n-grp.a)).sum()
        # Synthetic replications of one physical decision share a score. They
        # are not distinct opportunities and would otherwise force tie pairs.
        self_counts=h.groupby('origin_id').y.agg(['sum','count'])
        own=(self_counts['sum']*(self_counts['count']-self_counts['sum'])).sum()
        pairs.append(dict(model=score,matched_auc=(wins-.5*own)/(poss-own),pairs=poss-own,excluded_same_origin=own))
    return pairs


def main():
    d=add_analytical_priors(pd.read_parquet(HERE/'paths.parquet'))
    ctx=d[['origin_id','date','base','align','session_bucket']].copy()
    ctx['geometry_bin']=np.minimum(9,np.floor(10*d.geometry).astype(int))
    good=d.real_follow.notna()&d.mirror_follow.notna()
    actual=branch(d,'real');r=branch(d[good],'real');z=branch(d[good],'mirror')
    variants={'actual_canonical':actual,'actual_common':r,'symmetric_common':pd.concat([r,z],ignore_index=True)}
    if (HERE/'fair_paths.parquet').exists():variants['fair_steps']=pd.read_parquet(HERE/'fair_paths.parquet')
    stats=[];bins=[]
    for name,frame in variants.items():
        h=frame[np.maximum(frame.f,frame.i)>=1].merge(ctx,on='origin_id',validate='many_to_one')
        h['y']=(h.f>h.i).astype(int)
        for cols in [['fold_id','base'],['fold_id','base','align','session_bucket'],
                ['date','base','align','session_bucket'],['date','base','align','session_bucket','geometry_bin']]:
            for out in matched_auc(h,cols):stats.append(dict(cohort=name,groups='/'.join(cols),**out))
        for k,g in h.groupby('geometry_bin'):
            bins.append(dict(cohort=name,geometry_bin=k,n=len(g),unique_origins=g.origin_id.nunique(),
                actual_rate=g.y.mean(),avg_geometry=g.geometry.mean(),avg_analytic=g.analytic.mean(),
                forecast_lstm=g.lstm.mean(),forecast_ssd=g.ssd.mean()))
    pd.DataFrame(stats).to_csv(HERE/'context_auc.csv',index=False)
    pd.DataFrame(bins).to_csv(HERE/'geometry_bins.csv',index=False)
    p=d[good].copy()
    for name in ['real','mirror']:
        f=p[name+'_follow'];i=p[name+'_opp'];p[name+'_class']=np.where(np.maximum(f,i)<1,'neither',np.where(f>i,'follow','invert'))
    pd.crosstab(p.real_class,p.mirror_class).to_csv(HERE/'outcome_pair_cells.csv')
    print(pd.DataFrame(stats).query("groups=='date/base/align/session_bucket' and model in ['lstm','ssd','geometry']").to_string(index=False))


if __name__=='__main__':main()
