import numpy as np
import pandas as pd
import torch

from .day_range_routes import origins,resolve
from .legacy_cautious import switch_loss
from .legacy_strategy_allocation import account,select_day


def test_confirmed_excursion_uses_an_already_seen_peak_and_a_symmetric_race():
    t=np.arange(7,dtype=np.int64)*180000
    one=np.ones(7)
    cl=np.array([100.,101.,104.,106.,104.9,109.9,100.])
    args=(t,one.astype(np.int64),cl,100.*one,90.*one,one,one,one.astype(np.int8),one.astype(bool),2.)
    plain=origins(*args,False)
    confirmed=origins(*args,True)
    assert plain[:,0].tolist()==[2.] and confirmed[:,0].tolist()==[4.]
    truncated=tuple(v[:5] if isinstance(v,np.ndarray) else v for v in args)
    assert np.array_equal(origins(*truncated,True),confirmed)
    # At the confirmation close 104.9, a move to 109.8 resolves outward before the later return.
    race=resolve(np.array([4]),np.array([1]),np.array([100.]),t,args[1],cl,args[7])
    assert race.tolist()==[[5,1]]
    broken=t.copy()
    broken[5:]+=180000
    assert resolve(np.array([4]),np.array([1]),np.array([100.]),broken,args[1],cl,args[7]).tolist()==[[-1,-1]]


def test_asymmetric_gradient_applies_to_new_risk_only():
    pred=torch.tensor([2.,-2.,2.,-2.],requires_grad=True)
    target=torch.zeros(4)
    mask=torch.tensor([True,True,False,False])
    switch_loss(pred,target,mask,.5).backward()
    assert torch.equal(pred.grad,torch.tensor([.375,-.125,.25,-.25]))


def test_allocator_keeps_trade_across_observed_days_and_censors_a_spell_ending_open():
    pos=np.array([1,1,0,0,1],np.int8)
    bid=np.array([100.,101.,103.,104.,108.])
    day=np.array([0,0,1,1,2])
    net,opens,qty,end=account(pos,bid,bid+.4,day,np.array([True,False,True]),np.array([False,True,True]))
    assert np.allclose(net[:2],[.6,2.]) and np.isnan(net[2])
    assert opens.tolist()==[1,0,1] and qty.tolist()==[1,1,1] and end.tolist()==[1,0,1]


def test_weekly_allocator_retains_idle_days_and_skips_unresolved_weeks():
    ix=pd.date_range("2026-01-05",periods=25,freq="B")
    history=pd.DataFrame({"a":np.full(25,.2),"b":np.tile([4.,0.,0.,0.,-5.],5),"WAIT":np.zeros(25)},index=ix)
    history.iloc[4,0]=np.nan
    assert select_day(history,"weekly")=="a"
    history.loc[:ix[9],"a"]=np.nan
    assert select_day(history,"weekly")=="WAIT"
