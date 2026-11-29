"""Local opposing prints at the exact proposed price, observed before sending each limit."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from experiments.sixhour_flow.features import trades_source
from .passive import DEST,DAYS,NS
from .paths import BASE
from .scores import account


def native(day):
    f=pd.read_parquet(DAYS/(day+'.parquet')).drop_duplicates(['id','depth']);src=trades_source(day)
    if not src.exists():return [dict(id=r.id,depth=r.depth,available=False) for r in f.itertuples()]
    q=pd.read_parquet(src,columns=['ts_recv','price','size','side']);t=q.ts_recv.to_numpy();p=np.rint(q.price.to_numpy()*10).astype('int64')
    assert np.allclose(p/10.,q.price,atol=1e-6) and (np.diff(t)>=0).all();direction=q.side.to_numpy();vol=q['size'].to_numpy();records=[]
    for r in f.itertuples():
        now=r.signal;price=int(round(r.limit*10));rec=dict(id=r.id,depth=r.depth,available=True);hi=t.searchsorted(now,'right');opponent=65 if r.side>0 else 66
        for sec in (5,30,120):
            lo=t.searchsorted(now-sec*NS,'right');px=p[lo:hi];v=vol[lo:hi];ag=direction[lo:hi];known=(ag==65)|(ag==66);at=(px==price)&(ag==opponent)
            through=((px-price)*r.side<0)&(ag==opponent);rec.update({f'at_qty{sec}':float(v[at].sum()),f'at_prints{sec}':int(at.sum()),
                f'through_qty{sec}':float(v[through].sum()),f'opposing_qty{sec}':float(v[ag==opponent].sum()),f'unknown_qty{sec}':float(v[~known].sum()),
                f'since_at{sec}':(now-t[lo+np.flatnonzero(at)[-1]])/NS if at.any() else np.nan})
        records.append(rec)
    return records


def run(reuse=False):
    meta=json.loads((DEST/'protocol.json').read_text());dates=meta['all_dates']
    stored=DEST/'local_prints.parquet'
    if reuse:local=pd.read_parquet(stored)
    else:
        with ThreadPoolExecutor(2) as pool:out=[r for part in pool.map(native,dates) for r in part]
        local=pd.DataFrame(out);local.to_parquet(stored,index=False)
    rows=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in dates],ignore_index=True);size=pd.read_parquet(DEST/'visible_best.parquet',columns=['id','own_lots','opposite_lots'])
    place=pd.read_parquet(DEST/'price_visits.parquet',columns=['id','depth','limit','visits30','dwell30','beyond30','last_prior_age30','last_prior_lots30'])
    count=len(rows)
    rows=rows.merge(local,on=['id','depth'],validate='many_to_one').merge(size,on='id',validate='many_to_one').merge(place,on=['id','depth','limit'],validate='many_to_one')
    assert len(rows)==count, 'The local price features must match the actually posted absolute price.'
    threshold=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    rows=rows[rows.prob>=threshold];market=account(rows.drop_duplicates('id').assign(pnl=lambda v:v.market,end=lambda v:v.market_end));rows=rows[rows.id.isin(market.id)].copy()
    rows['hit']=rows.status.eq('filled');rows['at_share']=rows.at_qty30/(rows.opposing_qty30+1.);rows['depth_relative']=np.log1p(rows.own_lots)-np.log1p(rows.at_qty30)
    results=[];strata=[]
    for (depth,ttl),g in rows.groupby(['depth','ttl']):
        g=g[g.status.ne('unresolved')&g.available&g.visits30.notna()].reset_index(drop=True);tr=g.split.eq('train');y=g.hit.to_numpy(int)
        x=pd.DataFrame(dict(at=np.log1p(g.at_qty30),through=np.log1p(g.through_qty30),v=np.log1p(g.opposing_qty30),
             spread=g.post_spread,room=g.signal_room,own=np.log1p(g.own_lots),age=g.since_at30.fillna(31.),
             visits=np.log1p(g.visits30),dwell=g.dwell30/30.,beyond=g.beyond30/30.,book_age=g.last_prior_age30.fillna(31.),old_lots=np.log1p(g.last_prior_lots30.fillna(0.))))
        for name,cols in [('constant',[]),('spread_room',['spread','room']),('local_prints',['spread','room','at','through','v','age']),
                          ('local_book',['spread','room','at','through','v','age','own']),
                          ('price_visits',['spread','room','visits','dwell','beyond','book_age','old_lots']),
                          ('local_and_visits',list(x.columns))]:
            if not cols:pred=np.full(len(g),y[tr].mean())
            else:
                dev=x.loc[tr,cols];med=dev.median().fillna(0.);scale=dev.std().replace(0,1).fillna(1);a=((x[cols].fillna(med)-med)/scale).clip(-6,6)
                clf=LogisticRegression(C=.4,max_iter=200).fit(a[tr],y[tr]);pred=clf.predict_proba(a)[:,1]
            for split,h in g.groupby('split'):
                ix=h.index;yy=y[ix];pr=pred[ix];results.append(dict(depth=depth,ttl=ttl,model=name,split=split,n=len(ix),fill_rate=yy.mean(),
                    brier=np.mean((yy-pr)**2),auc=roc_auc_score(yy,pr) if np.unique(yy).size>1 else np.nan))
        for feat in ['at_qty30','through_qty30','own_lots','at_share','depth_relative','visits30','dwell30','beyond30']:
            cut=g.loc[tr,feat].quantile([.33,.67]).dropna().unique();bins=pd.cut(g[feat],np.r_[-np.inf,cut,np.inf],include_lowest=True)
            for (split,key),h in g.groupby([g.split,bins],observed=True):
                ok=h.pnl.notna()&h.market.notna();delta=h.loc[ok,'pnl']-h.loc[ok,'market']
                strata.append(dict(depth=depth,ttl=ttl,feature=feat,group=str(key),split=split,n=len(h),fills=int(h.hit.sum()),fill_rate=h.hit.mean(),
                    delta=delta.sum(),mean=delta.mean(),post10=h.loc[h.hit,'post10'].mean()))
    folder=DEST/'learning';folder.mkdir(exist_ok=True);pd.DataFrame(results).to_csv(folder/'local_print_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(folder/'local_print_groups.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reuse',action='store_true');run(ap.parse_args().reuse)
