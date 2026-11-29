"""Keep all opportunities from the same week together in forecast uncertainty."""
import numpy as np
import pandas as pd
from .gru_initial import ROOT


def draws(d,weights,week):
    values,score=np.unique(d.p.to_numpy(),return_inverse=True);n=len(values);yy=d.y.to_numpy(int)
    mask=np.zeros((weights.shape[1],n,2));np.add.at(mask,(week,score,yy),1)
    positives=weights@mask[:,:,1];negatives=weights@mask[:,:,0];nm=np.cumsum(negatives,axis=1)-.5*negatives
    return (positives*nm).sum(axis=1)/(positives.sum(axis=1)*negatives.sum(axis=1))


def run():
    f=pd.read_parquet(ROOT/'target_forecasts.parquet');rows=[]
    for tag,lo,hi in [('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        s=f[f.day.between(lo,hi)]
        for k,z in s.groupby('target'):
            base=z[z.view.eq('scale')].sort_values('entry');u=z[z.view.eq('full')].sort_values('entry')
            assert base.entry.tolist()==u.entry.tolist()
            weeks,grp=np.unique(pd.to_datetime(base.day).dt.to_period('W-SUN').astype(str),return_inverse=True);nw=len(weeks)
            rng=np.random.default_rng(29110518);i=rng.integers(nw,size=(2500,(nw+1)//2));idx=((i[:,:,None]+np.arange(2))%nw).reshape(2500,-1)[:,:nw]
            weights=np.zeros((2500,nw));np.add.at(weights,(np.arange(2500)[:,None],idx),1);mask=np.vstack([np.ones(nw),weights])
            a=draws(base,mask,grp);b=draws(u,mask,grp)
            for name,val in [('scale',a),('full',b),('full_minus_scale',b-a)]:
                low,high=np.nanquantile(val[1:],[.025,.975]);rows.append(dict(period=tag,target=k,view=name,states=len(base),weeks=nw,auc=val[0],lower=low,upper=high))
    pd.DataFrame(rows).to_csv(ROOT/'target_intervals.csv',index=False)


if __name__=='__main__':run()
