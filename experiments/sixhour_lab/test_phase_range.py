import numpy as np
import pandas as pd

from .phase_hybrid import portfolio
from .phase_range_minutes import MIN,first,outcome
from .phase_range_adaptive import decisions
from .legacy_native_mosaic import features


def test_double_cross_has_two_possible_intrabar_exits_but_one_later_market_order():
    t=np.arange(6,dtype=np.int64)*MIN
    op=np.array([100.,100.,100.,100.4,100.3,101.])
    hi=op+.1
    lo=op-.1
    hi[2]=103.
    lo[2]=97.
    cash,floor,ceil,both,k=outcome(t,op,hi,lo,op,1,5*MIN,100.,2.,1,.225)
    assert both==1 and k==3
    assert np.allclose([cash,floor,ceil],[-.05,-2.225,1.775])
    broken=t.copy()
    broken[3:]+=MIN
    assert np.isnan(outcome(broken,op,hi,lo,op,1,5*MIN,100.,2.,1,.225)[0])


def test_range_confirmed_only_after_the_first_completed_minute():
    t=np.arange(29,dtype=np.int64)*MIN
    close=np.full(len(t),98.)
    hi=close.copy()
    hi[20]=100.05
    assert first(t,close,hi,close,close,0,18,28,18*MIN,28*MIN,100.,False)==(20,1)
    assert first(t,close,hi,close,close,0,18,28,18*MIN,28*MIN,100.,True)==(-1,0)
    assert first(t,close,hi,close,close,0,18,21,18*MIN,28*MIN,100.,True)==(-2,0)
    permitted=np.array([18,19,22,23],dtype=np.int64)*MIN
    v=np.full(len(permitted),98.)
    assert first(permitted,v,v,v,v,0,0,4,18*MIN,22*MIN,100.,True)==(-2,0)


def test_one_contract_cannot_be_spent_on_a_second_signal_while_an_order_is_open():
    d=pd.DataFrame(dict(date=["2026-06-08"]*3,ticket=["phase","gru","gru"],direction=[1,-1,1],
                        phase=["London"]*3,signal_ns=[5,7,15],end_ns=[10,11,18],net=[1.6,30.,-1.]))
    r,p=portfolio(d,["2026-06-08"],"first_free")
    assert r.opens.iat[0]==2 and r.skipped_busy.iat[0]==1
    assert np.isclose(r.money.iat[0],.6) and p.signal_ns.tolist()==[5,15]
    d.loc[0,["end_ns","net"]]=[-1,np.nan]
    r,p=portfolio(d,["2026-06-08"],"first_free")
    assert np.isnan(r.money.iat[0]) and p.signal_ns.tolist()==[5]


def test_changing_the_future_payoffs_leaves_all_prior_phase_choices_intact():
    d=pd.DataFrame(dict(day=pd.date_range("2023-01-01",periods=60).strftime("%Y-%m-%d"),
                        phase="London",previous_range=np.linspace(5.,25.,60),status="offered",
                        reflect=np.ones(60),**{"pass":-np.ones(60)}))
    saved=decisions(d)
    d.loc[42:,["pass","reflect"]]=[500.,-500.]
    changed=decisions(d)
    assert saved.loc[:42,"online20"].equals(changed.loc[:42,"online20"])
    assert (saved.loc[9:,"online20"]==-1).all() and changed.online20.iat[-1]==1
    # The output regression may see only the explicit predictor whitelist.
    assert set(features("sequence_map")).isdisjoint({"parent","mature","opposite","end_ns","net"})
