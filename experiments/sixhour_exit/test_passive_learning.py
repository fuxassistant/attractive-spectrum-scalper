import numpy as np
import pandas as pd
from experiments.sixhour_exit.passive_learn import fit,select
from experiments.sixhour_exit.passive_policy_null import byweek


def test_label_outcomes_after_update_cannot_alter_fit():
    x=pd.DataFrame({'a':np.arange(270.)});tr=np.arange(270)<245;apply=np.arange(270)==245
    y=pd.Series((np.arange(270)%3==0).astype(float));first=fit(x,tr,apply,y,'fill_probability')
    y.loc[245:]=1-y.loc[245:];x.loc[246:,'a']=np.nan
    assert np.allclose(first,fit(x,tr,apply,y,'fill_probability'))


def test_cash_threshold_keeps_the_original_market_route_as_the_default():
    z=pd.DataFrame(dict(id=['a','a','b','b'],method=['0_15','1_60']*2,depth=[0.,1.]*2,post_spread=.4,
           market=[1.,1.,-1.,-1.],market_end=5,pnl=[0.,0.,.6,.8],end=6,status='filled'))
    p=z[['id','method']].assign(decomposed=[-.1,0.,.12,.25]);out=select(z,p,'decomposed','half_spread').set_index('id')
    assert out.at['a','method']=='market' and out.at['a','pnl']==1.
    assert out.at['b','method']=='1_60' and out.at['b','pnl']==.8
    p['market_value']=[-.5,-.5,-.04,-.04]
    active=select(z,p,'decomposed','half_spread',True).set_index('id')
    assert list(active.index)==['b'] and active.at['b','method']=='1_60'


def test_unresolved_order_excludes_subsequent_exposure_until_the_next_day():
    dt=np.array([0,0,1,2]);w=np.array([0,0,0,1]);sig=np.array([0,9,20,100],dtype=np.int64)
    end=np.array([[-1],[10],[22],[104]],dtype=np.int64);cash=np.array([[np.nan],[99.],[1.],[2.]])
    got=byweek(dt,w,sig,end,cash,np.zeros(4,np.int64),2)
    assert np.isnan(got[0]) and got[1]==2.
