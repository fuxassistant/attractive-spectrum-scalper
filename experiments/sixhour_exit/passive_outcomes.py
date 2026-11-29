"""Interpret adverse selection via original destination, stop and time from signal to destination."""
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS
from .paths import BASE
from .scores import account


def run():
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates']
    f=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in dates],ignore_index=True)
    base=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25);f=f[f.prob.ge(base)]
    kinds={1:'return',2:'stop',0:'clock',-1:'unknown'};rows=[]
    for (split,depth,ttl),g in f.groupby(['split','depth','ttl']):
        chosen=account(g.assign(pnl=g.market,end=g.market_end));g=g.set_index('id').loc[chosen.id].reset_index()
        g['market_reason']=g.market_status.map(kinds);assert g.market_reason.notna().all()
        g['t_event']=(g.market_end-g.signal)/1e9-.1
        g['bucket']=np.select([g.t_event.lt(0),g.t_event.le(15),g.t_event.le(60),g.t_event.le(300)],['unknown','0_15s','15_60s','60_300s'],default='over_300s')
        g['delayed']=(g.fill-g.arrival)/1e9;g['settled']=g.pnl.notna()&g.market.notna()
        for bins,level in [(['market_reason'],'reason'),(['market_reason','bucket'],'reason_time')]:
            for keys,h in g.groupby(bins):
                keys=(keys,) if isinstance(keys,str) else keys
                ok=h[h.settled];fill=ok.status.eq('filled')
                rows.append(dict(split=split,depth=depth,ttl=ttl,group=level,reason=keys[0],bucket=keys[1] if len(keys)>1 else 'all',
                    signals=len(h),known=len(ok),fills=int(fill.sum()),fill_rate=fill.mean(),
                    market_fill=ok.loc[fill,'market'].sum(),market_miss=ok.loc[~fill,'market'].sum(),passive=ok.pnl.sum(),
                    median_wait=ok.loc[fill,'delayed'].median(),median_market_life=ok.t_event.median()))
    pd.DataFrame(rows).to_csv(DEST/'full'/'original_destinations.csv',index=False)


if __name__=='__main__':run()
