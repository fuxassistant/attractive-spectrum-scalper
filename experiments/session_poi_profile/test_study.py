import numpy as np
import pandas as pd

from .build import cycles, boundaries
from .study import historical_features, book, session_lags, SESSION_COLS
from .repeated_four import next_four
from .magnitude import excursion
from .pressure import attempts


def test_rearm_requires_departure_and_measures_only_completed_excursions():
    m=np.array([-3.,0.,-.4,-2.,-5.,0.,-2.,-3.,0.,2.])
    t=np.arange(len(m),dtype=np.int64)
    a=cycles(t,m,np.ones(len(t)),0,len(t),0,0.)
    assert [v[0] for v in a]==[1,3,5,6,8,9]
    assert a[4][3:7]==(3.,5.,-1,-1)
    b=cycles(t[:9],m[:9],np.ones(9),0,9,0,0.)
    assert [r[:3] for r in b]==[r[:3] for r in a[:-1]]
    assert np.allclose(a[4],b[-1],equal_nan=True)


def test_history_excludes_unsettled_and_equal_timestamp():
    start=boundaries("2026-06-01")[1]
    times=start+np.array([0,10,20,30])*10**9
    f=pd.DataFrame(dict(day="2026-06-01",symbol="GC",stage="leave",phase="London",ns=times,id=list("abcd"),
        fade=[-1.,-2.,9.,8.],push=1.,fade_end=start+np.array([10,20,60,70])*10**9,
        push_end=start+np.array([10,20,60,70])*10**9))
    h=historical_features(f)
    assert h.past_count.tolist()==[0,0,1,2] and h.loss2.tolist()==[False,False,False,True]
    h2=historical_features(f.assign(fade=[-1.,-2.,-10000.,-9999.]))
    np.testing.assert_allclose(h.h15_fade,h2.h15_fade,equal_nan=True)


def test_previous_day_obeys_contract_and_missing_business_date():
    f=pd.DataFrame(dict(day=["2026-06-05","2026-06-08","2026-06-10","2026-06-11"],
                        symbol=["A","A","A","B"]))
    for c in SESSION_COLS: f[c]=[1.,2.,3.,4.]
    v=session_lags(f).prev_NY_move
    assert v.iloc[1]==1 and v.isna().sum()==3


def test_open_time_controls_pending_and_opposite_trades():
    f=pd.DataFrame(dict(day="d",id=["a","b","c"],ns=[1,3,8],fade_end=[4,6,11],fade=[1.,2.,3.],
        phase="NY",n=1,delay_sig=[5,6,10],delay_end=[9,9,12],delay=[-1.,1.,2.]))
    result=book(f,np.array(["delay","fade","fade"]))
    assert result.id.tolist()==["b","c"]


def test_deeper_trigger_expires_at_return_and_never_climbs_across_gap():
    t = np.arange(4,dtype=np.int64) * 10**9
    segments = np.zeros(4,dtype=np.int64)
    mid = np.array([2.,3.,.5,4.])
    assert next_four(t,t,mid,segments,0,t[-1]+1,1,0.)==-1
    mid[2]=4.
    assert next_four(t,t,mid,segments,0,t[-1]+1,1,0.)==t[2]
    segments[2:]=1
    assert next_four(t,t,mid,segments,0,t[-1]+1,1,0.)==-1
    prices=(mid*10).astype(np.int64)
    maximum,status=excursion((t,t,prices-1,prices+1,segments),0,t[-1],1,0.)
    assert maximum==3. and status==-1


def test_two_approaches_require_reversals_before_the_current_touch():
    past = np.array([80,50,60,66,30,39])
    count,previous,last = attempts(past)
    assert count==1 and np.isnan(previous) and last==2.5
    assert attempts(np.r_[past,40])==(2,2.5,1.5)
    count,previous,last = attempts(np.r_[past,40,10,22,16])
    assert count==0 and np.isnan(previous) and np.isnan(last)
