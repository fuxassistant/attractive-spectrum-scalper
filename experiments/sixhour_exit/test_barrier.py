import numpy as np
import pandas as pd
from experiments.sixhour_exit.barrier import model


def test_prior_reproduces_the_flat_payoff_under_bracket_geometry():
    loss=np.array([.5,1.,2.]);distance=np.array([4.,2.,1.])
    p=loss/(loss+distance)
    assert np.allclose(p*distance-(1-p)*loss,0.)


def test_low_support_uses_bracket_prior_without_observing_future():
    x=pd.DataFrame({'eff':[.1,.2,.3]});train=np.array([True,False,False]);apply=~train
    assert np.array_equal(model(x,train,apply,np.array([.4,.3,.8]),np.array([1,1,0])),np.array([.3,.8]))


def test_future_outcome_and_unrelated_rows_do_not_change_current_probability():
    x=pd.DataFrame({'eff':np.arange(50.)});p=np.full(50,.3);y=np.array([i%3==0 for i in range(50)])
    train=np.arange(50)<42;apply=np.arange(50)==42
    initial=model(x,train,apply,p,y.copy());y[42:]=~y[42:];x.loc[43:,'eff']=np.nan
    assert np.allclose(model(x,train,apply,p,y),initial)
