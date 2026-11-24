"""Add the same prior-only stopping drift to each residual forecast and test executable actions."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from extract import HERE,CROSS,NS


def main():
    source=pd.read_parquet(CROSS/'residual/rows.parquet')
    z=pd.read_parquet(HERE/'predictions.parquet')
    bank=np.load(CROSS/'residual/inputs.npz')
    np.testing.assert_array_equal(bank['origin_id'],source.origin_id)
    state=bank['static'];fields=json.loads((CROSS/'residual/layout.json').read_text())['fields']
    geom=[fields.index(i) for i in ('scale','confirmation','side','x_spread','grid_init','align','dist_next_follow','dist_next_reverse','log_coarse_age')]
    parts=[]
    for f in range(8):
        test=source.fold_id.eq(f);boundary=source.loc[test,'signal_ns'].min()
        train=source.fold_id.lt(f)&source.signal_ns.lt(boundary-31*60*NS)&source.paired&source.mature_ns.lt(boundary)
        h=source[test].copy()
        for label in ['midnull','real_cost']:
            net=HistGradientBoostingRegressor(max_leaf_nodes=7,min_samples_leaf=35,learning_rate=.06,max_iter=60,
                      l2_regularization=4.,early_stopping=False,random_state=9173)
            net.fit(state[train][:,geom],source.loc[train,label].clip(-12,12))
            h[label+'_pred']=net.predict(state[test][:,geom])
        parts.append(h[['origin_id','date','session_bucket','scale','confirmation','side','real_follow','real_opp','midnull_pred','real_cost_pred']])
    d=z.merge(pd.concat(parts),on='origin_id',validate='many_to_one');d['signed']=d.midnull_pred+d.value
    rows=[]
    for name,g in d.groupby('variant'):
        for rule,act in [('all',np.where(g.signed>=0,1,-1)),('after_estimated_spread',np.where(g.signed.abs()>g.real_cost_pred.clip(lower=0),np.where(g.signed>=0,1,-1),0))]:
            g=g.assign(action=act)
            for per,h in [('all',g),*g.groupby('week')]:
                pay=h.dropna(subset=['real_follow','real_opp']).copy();q=pay.action
                v=np.select([q==1,q==-1],[pay.real_follow,pay.real_opp],default=0.)
                pay['F']=q.eq(1);pay['I']=q.eq(-1)
                groups=pay.groupby(['date','session_bucket','scale','confirmation','side'])
                matched=(groups.F.transform('mean')*pay.real_follow+groups.I.transform('mean')*pay.real_opp).sum()
                rows.append(dict(variant=name,week=per,rule=rule,offered=len(h),asked=int(h.action.ne(0).sum()),net=float(v.sum()),
                           known=int(q.ne(0).sum()),unknown=int(h.action.ne(0).sum()-q.ne(0).sum()),follow=int(q.eq(1).sum()),matched=matched,
                           wait=0,always_follow_same_entries=pay.loc[q.ne(0),'real_follow'].sum(),always_invert_same_entries=pay.loc[q.ne(0),'real_opp'].sum()))
    summary=pd.DataFrame(rows);summary.to_csv(HERE/'action.csv',index=False)
    print(summary.query("week=='all'").round(2).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
