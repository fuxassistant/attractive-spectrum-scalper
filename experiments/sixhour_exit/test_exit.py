import numpy as np
import pytest
import pandas as pd
from experiments.landmark_level_routes.paths import NS,LAT
from experiments.sixhour_exit.paths import simulate,select_poi
from experiments.sixhour_exit.learn import fit


def tape(prices):
    t=np.arange(len(prices),dtype=np.int64)*NS
    px=np.rint(np.asarray(prices)*10).astype(np.int32)
    return t,t,px-1,px+1,np.zeros(len(px),np.int32)


@pytest.mark.parametrize("sign",[1,-1])
def test_next_poi_path_mirrors_and_preserves_latency(sign):
    data=tape(100+sign*np.array([0,2,3,4,5,6,7.]))
    result=simulate(data,0,NS,6*NS,sign,100+sign*2,100+sign*4,1.,False)
    pnl,end,reason,_,_=result
    assert end==4*NS+LAT and reason==1 and pnl==pytest.approx(4.8)


def test_stopped_on_published_quote_before_next_target():
    data=tape([100,103,101,102,106,107])
    pnl,end,reason,_,_=simulate(data,0,NS,4*NS,1,103.,105.,1.,False)
    assert end==2*NS+LAT and reason==2 and pnl==pytest.approx(.8)


def test_new_book_epoch_censors_both_legs():
    raw,t,b,a,seg=tape([100,103,104,104,105,110])
    seg[3:]=1
    pnl,end,_,extra,_=simulate((raw,t,b,a,seg),0,NS,4*NS,1,103.,109.,1.,True)
    assert end==-1 and np.isnan(pnl) and np.isnan(extra)


def test_first_favourable_push_can_fund_only_one_add():
    data=tape([100,103,105,106,106,107,108,109])
    pnl,end,reason,extra,filled=simulate(data,0,NS,6*NS,1,103.,107.5,1.,True)
    assert filled==2*NS+LAT and filled<end and reason==0
    assert pnl==pytest.approx(7.8) and extra==pytest.approx(2.8)


def test_published_bank_excludes_future_and_uses_facing_lip():
    births=pd.DataFrame(dict(published=[3*NS,NS,2*NS],bank=['clock']*3,bin=[204,210,210],
        source=['night']*3,kind=['extreme']*3,day=['2026-01-02','2026-01-01','2026-01-02']))
    goal,dist,stamp,_,dates=select_poi(births,'clock',2*NS,100.,1,.5)
    assert (goal,dist,stamp,dates)==(104.5,4.5,2*NS,2)


def test_fit_cannot_change_from_future_features_or_outcomes():
    x=pd.DataFrame({'a':np.arange(50.)}); y=pd.Series(np.arange(50.)*.2)
    train=x.index<42;valid=x.index==42
    expected=fit(train,x,y,valid)
    x.loc[43:,'a']=np.nan;y.loc[42:]=-100000
    assert np.array_equal(expected,fit(train,x,y,valid))
