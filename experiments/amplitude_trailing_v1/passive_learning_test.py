from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_trailing_v1 import passive_learning as lab


def panel():
    n=5;k=len(lab.ARENA)
    x=pd.DataFrame({"date":["2025-12-01"]*n,"gate":["OBSERVED"]*4+["UNOBSERVED"],
                    "risk":np.ones(n),"side":np.ones(n),"eligible":np.ones(n,bool)})
    y={v:np.full((n,k),np.nan) for v in ("net","mae","giveback","fill","price","hs","post","stamp","proof")}
    for t in y.values():t[:,0]=0.
    y["net"][:4,1]=[-1,2,-3,4];y["fill"][:4,1]=1
    y["net"][:3,3]=[1,0,0];y["fill"][:3,3]=[1,0,0]
    y["price"][0,1]=100.2;y["price"][0,3]=99.8
    y["hs"][0,1]=.1;y["hs"][0,3]=-.2
    y["post"][0,1]=.2;y["post"][0,3]=-.1
    y["stamp"][0,1]=1;y["stamp"][0,3]=3;y["proof"][0,3]=3
    return x,y


def test_paired_spread_lag_and_missed_markets_add_up_exactly():
    x,y=panel()
    d,s=lab.decomposition(x,y,lab.fixed_action(x,3),"check",False)
    assert d["paired_known"]==3 and d["paired_fills"]==1 and d["no_fill"]==2
    assert d["paired_delta"]==pytest.approx(3.)
    assert d["entry_price_saving"]==pytest.approx(.4)
    assert d["timing_component"]==pytest.approx(.1)
    assert d["own_halfspread_saving"]==pytest.approx(.3)
    assert d["exit_remainder"]==pytest.approx(1.6)
    assert d["avoided_negative_market"]==3 and d["missed_positive_market"]==2
    assert d["signed_10s_fill_difference"]==pytest.approx(-.3)
    assert s[0]["common_fills"]==1


def test_unknown_signal_kept_distinct_from_permanently_flat_choice():
    x,y=panel()
    passive=lab.payoff(x,y,lab.fixed_action(x,3))
    assert np.isnan(passive[-2:]).all() and passive[1:3].tolist()==[0.,0.]
    assert np.array_equal(lab.payoff(x,y,lab.fixed_action(x,0),True),np.zeros(5))


def test_features_ignore_future_queue_fields_and_respect_action_restrictions():
    x,_=panel()
    for c in lab.PRICE+lab.FLOW:
        x[c]=np.zeros(len(x))
    a=lab.design(x,True)
    x["ahead"]=99;x["fill_px"]=10003.;x["hard_net"]=1000.
    assert np.array_equal(a,lab.design(x,True))
    score=np.zeros((len(x),len(lab.ARENA)));score[:,3]=5.
    assert lab.decide(x,score,"execution",0.)[0]==3
    assert lab.decide(x,score,"fallback",0.)[0]==1
    assert lab.decide(x,score,"execution",0.)[-1]==-1


def test_signal_before_future_arrival_gap_visible_without_proof_of_market_fill(tmp_path,monkeypatch):
    ns=lab.NS
    t=np.array([0,ns,2*ns,31*ns])
    day=SimpleNamespace(t_ns=t,bid=np.array([101.9,101.9,100.8,104.]),ask=np.array([102.1,102.1,101.,104.2]),
                        segment=np.array([1,1,1,2]),epoch=np.array([3,3,3,4]))
    monkeypatch.setattr(lab.episodes,"load_native",lambda d:day)
    flow=(np.array([0,2*ns,2*ns+1]),np.array([3,3,3]),np.ones(3,bool),np.zeros((3,14)))
    flow[3][-1,0]=999
    monkeypatch.setattr(lab,"source_flow",lambda d:flow)
    d=tmp_path/"days"/"2025-12-01";d.mkdir(parents=True)
    r={v:0 for v in lab.ORIGIN_COLS}
    r.update(date="2025-12-01",origin_id=1,decision_ns=ns,quote_index=1,segment=1,eligible=True,
             admission_reason="OK",lower=100.,upper=110.,width=10.,position_frac=.2,spread=.2)
    pd.DataFrame([r]).to_parquet(d/"origins.parquet")
    ee=[]
    for i,mode in enumerate(("touch","return")):
        ee.append(dict(origin_id=1,entry_id=4+i,side=1,entry_mode=mode,entry_level=101.,
                       confirm_distance=0. if i==0 else 1.,target_level=105.,stop_level=99.,
                       risk_unit=2.5,entry_status=2,entry_offset_ns=-1,entry_price=999.))
    pd.DataFrame(ee).to_parquet(d/"entries.parquet")
    x=lab.day_x(tmp_path,"2025-12-01").set_index("entry_mode")
    assert x.loc["touch","gate"]=="OBSERVED" and x.loc["touch","gate_ns"]==2*ns
    assert x.loc["touch","flow_record_ns"]==2*ns and x.loc["touch","book_imb"]==0
    assert x.loc["return","gate"]=="UNOBSERVED"
    assert "entry_price" not in x
