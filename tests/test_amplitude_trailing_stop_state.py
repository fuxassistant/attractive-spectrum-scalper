import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_trailing_v1.stop_state import NS, first_stop, flow_features, COUNTERS
from experiments.amplitude_trailing_v1.stop_delay import active_at


def test_first_stop_starts_at_actual_fill_and_waits_for_supported_native_event():
    t=np.arange(6,dtype=np.int64)*NS
    bids=np.array([101.,104.,101.,98.,105.,96.])
    kind,now,i,path=first_stop(t,bids,bids+.1,int(2.3*NS),5*NS,1,99.,103.)
    assert (kind,now,i)==("BREACH",3*NS,3)
    assert path.tolist()==[2,3]
    assert first_stop(t,bids,bids+.1,0,5*NS,1,99.,103.)[:3]==("TARGET",NS,1)
    assert first_stop(t,bids,bids+.1,int(2.3*NS),3*NS,1,99.,103.)[0]=="TIMEOUT"
    assert first_stop(t[:3],bids[:3],bids[:3]+.1,2*NS,3*NS,1,99.,103.)[0]=="UNKNOWN"


def test_short_executable_ask_and_grouped_ties():
    t=np.array([0,1,1,2,3],dtype=np.int64)*NS
    ask=np.array([100.,103.,100.5,102.,97.])
    kind,now,i,_=first_stop(t,ask-.4,ask,0,3*NS,-1,102.,97.)
    assert (kind,now,i)==("BREACH",2*NS,3)


def test_flow_at_breach_uses_only_published_common_epoch():
    times=np.arange(12,dtype=np.int64)*NS
    s=pd.DataFrame({"t_ns":times,"epoch":np.ones(len(times)),"depth_bid_4":20.,"depth_ask_4":10.})
    for c in COUNTERS:s[c]=np.arange(len(s))
    s["c_trade_buy"]*=2
    pub=times+500_000_000
    cfg={"flow_windows_s":[5],"late_seconds_age_s":2}
    seg=np.ones(len(times),dtype=int)
    a=flow_features(s,pub,seg,8*NS,1,1,cfg)
    assert a["flow_available_ns"]==pub[7]
    assert a["flow_imbalance_5s"]==pytest.approx(.25)
    assert a["book_pressure4"]==pytest.approx(1/3)
    s.loc[8:,"c_trade_buy"]+=100
    assert flow_features(s,pub,seg,8*NS,1,1,cfg)==a
    seg[2]=3
    invalid=flow_features(s,pub,seg,8*NS,1,1,cfg)
    assert invalid["flow_known_5s"]==0 and np.isnan(invalid["flow_imbalance_5s"])


def test_delayed_decision_keeps_pending_exit_and_time_under_stop():
    ts=np.array([0,1,2,3,4,8,10,12],dtype=np.int64)*NS
    bid=np.array([100.,99.8,100.2,99.9,99.4,99.7,99.9,100.])
    alive,_,duration,reclaims,worst,best=active_at(ts,bid,bid+.1,0,12*NS,3*NS,1,100.,104.)
    assert alive==1 and duration==pytest.approx(2) and reclaims==1
    assert worst==pytest.approx(-.2) and best==pytest.approx(.2)
    # At 4s the extra adverse rule fires before the proposed observation.
    assert active_at(ts,bid,bid+.1,0,12*NS,4*NS,1,100.,104.)[:2]==(0,6)
    # Fully supported timeout timer can fire without another quote exactly at 8s.
    ts=np.array([0,5,10],dtype=np.int64)*NS
    mark=np.full(3,99.9)
    assert active_at(ts,mark,mark+.1,0,15*NS,8*NS,1,100.,104.)[:2]==(0,5)
    assert active_at(ts[:1],mark[:1],mark[:1]+.1,0,15*NS,NS,1,100.,104.)[0]==-1
