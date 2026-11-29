import numpy as np
import pandas as pd
from experiments.landmark_rules_v1 import context


def fixture(n=110):
    t=np.arange(n,dtype="int64")*context.NS+100*context.NS
    cols=list(dict.fromkeys(context.MOTION+context.VWAP+context.FLOW+context.FFT+context.WALL_COLUMNS))
    f={"t_ns":t,"available_ns":t+10000,"epoch":np.ones(n),"admissible":True}
    for j,k in enumerate(cols):
        f[k]=np.ones(n)*(j+.1)
        f[k+"__known"]=True
    for k,v in zip(context.WALL_COLUMNS,[100.,101.,102.,101.5]):
        f[k]=v
    q=pd.DataFrame(dict(t_ns=t,available_ns=t+5,epoch=np.ones(n),mid=101.4,bid=101.3,ask=101.5,
                        valid=True,book_valid=True,fresh_2s=True,decision_open=True))
    return pd.DataFrame(f),q


def test_available_and_prefix():
    f,q=fixture()
    q.loc[32,"fresh_2s"]=False
    f.loc[37,"available_ns"]=f.t_ns[37]+context.NS
    f.loc[75,"trade_buy_5s__known"]=False
    f.loc[76,"vwap_exact_900s_center__known"]=False
    all_data=context.build(f,q)
    k=88
    cut=context.build(f.iloc[:k],q.iloc[:k])
    for key in all_data:
        np.testing.assert_allclose(all_data[key][:k],cut[key],equal_nan=True)
    assert not all_data["quote_valid"][32] and not all_data["valid"][37]
    assert all_data["b_id"][70]==1 and all_data["c_id"][70]==3
    assert not all_data["inside"][76]
    assert all_data["x"][75,context.FEATURES.index("trade_buy_5s__known")]==0
    mask=context.FEATURES.index("displacement_15s_lag30__known")
    assert all_data["x"][60,mask]==0 and all_data["x"][69,mask]==1


def test_half_open_zone_and_tie():
    mid=np.array([1.,2.,3.,3.5])
    walls=np.tile([1.,2.,2.,3.],(4,1))
    lo,hi,b,c=context.bracket(mid,walls,np.ones(4,bool))
    np.testing.assert_allclose(lo,[1.,2.,np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(hi,[2.,3.,np.nan,np.nan],equal_nan=True)
    assert np.array_equal(b,[0,1,-1,-1]) and np.array_equal(c,[1,3,-1,-1])

