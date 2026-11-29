"""Independently mark after-fill liquidation on uncompressed as-of book groups."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .postfill import ROOT
from .passive import DAYS,LAT,NS


def run():
    state=pd.read_parquet(ROOT/'states.parquet');rng=np.random.default_rng(291129);reports=[]
    for split,g in state.groupby('split'):
        days=sorted(rng.choice(sorted(g.day.unique()),size=2,replace=False))
        for day in days:
            q=book(day);clock=q.available_ns.to_numpy();bid=q.bid_nano.to_numpy()/1e9;ask=q.ask_nano.to_numpy()/1e9
            observed=q.valid.to_numpy()&(bid>0)&(ask>bid)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0)
            epoch=q.epoch.to_numpy();reroll=np.r_[True,(np.diff(clock)>15*NS)|(np.diff(epoch)!=0)|(observed[1:]!=observed[:-1])]
            seg=np.where(observed,np.cumsum(reroll),-1);two=g[g.day.eq(day)];base=pd.read_parquet(DAYS/(day+'.parquet')).query("status=='filled'").drop_duplicates(['id','fill','depth'])
            f=two.merge(base[['id','fill','depth','limit','center','first_contact','deadline','end','pnl']],validate='many_to_one');checked=0
            for r in f.itertuples():
                get=lambda n:clock.searchsorted(n,'right')-1
                i,j,k=get(r.fill),get(r.now),get(r.now+LAT)
                assert r.hold_end==r.end and np.isclose(r.hold,r.pnl,equal_nan=True)
                if min(i,j,k)<0:continue
                if seg[i]!=seg[j] or seg[i]<0 or (r.now>=r.deadline) or 0<=r.first_contact<=r.fill:assert not r.eligible;continue
                exits=bid if r.side==1 else ask;historic=r.side*(exits[i:j+1]-r.limit)
                pending=(historic<=-4+1e-8).any() or (np.abs((bid[i:j+1]+ask[i:j+1])/2.-r.center)<=.5+1e-8).any()
                assert r.eligible!=pending
                if not r.eligible:continue
                assert np.isclose(r.mark,historic[-1],rtol=0,atol=1e-8)
                if seg[k]==seg[j] and clock[-1]>=r.now+LAT:
                    assert r.scratch_end==r.now+LAT and np.isclose(r.scratch,r.side*(exits[k]-r.limit),rtol=0,atol=1e-8)
                    checked+=1
            reports.append(dict(split=split,day=day,states=len(f),native_prices_checked=checked))
    forecasts=pd.read_parquet(ROOT/'forecasts.parquet');assert (forecasts.latest<forecasts.cutoff).all() and (forecasts.now>=forecasts.cutoff).all()
    (ROOT/'independent.json').write_text(json.dumps(dict(days=reports,forecasts=len(forecasts),cash_errors=0,prior_order_errors=0),indent=2))


if __name__=='__main__':run()
