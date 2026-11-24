"""Compare actual and fair-step outputs on identical origins and identical week resamples."""
import numpy as np
import pandas as pd
from mirror_stats import HERE,PRIOR,block_weights,measure,branch,add_analytical_priors


def main():
    p=add_analytical_priors(pd.read_parquet(HERE/'paths.parquet'))
    p=p[p.real_timer_f.notna()].copy()
    r=branch(p,'real');mir=branch(p,'mirror');pair=pd.concat([r,mir],ignore_index=True)
    f=pd.read_parquet(HERE/'fair_paths.parquet')
    weights=block_weights();values={}
    for name,df,n in [('real',r,1),('mirror_pair',pair,2),('fair_steps',f,16)]:
        _,v=measure(df,name,weights,n);values[name]=v
    rows=[]
    for left,right in [('real','fair_steps'),('mirror_pair','fair_steps'),('real','mirror_pair')]:
        for model in PRIOR+['follow','inverse']:
            a=values[left][model];b=values[right][model];rec=dict(left=left,right=right,model=model)
            for pos,key in [(0,'auc'),(2,'net'),(4,'gross')]:
                lo,hi=np.quantile(a[pos+1]-b[pos+1],[.025,.975])
                rec.update({key:a[pos]-b[pos],key+'_lo':lo,key+'_hi':hi})
            rows.append(rec)
    out=pd.DataFrame(rows);out.to_csv(HERE/'fair_contrasts.csv',index=False)
    print(out.query("left=='real' and right=='fair_steps' and model in ['lstm','ssd','geometry']").to_string(index=False))


if __name__=='__main__':main()
