import numpy as np
import pandas as pd
import pytest

from experiments.small_take_player.engine import leg, first_state, intervention, TAKE, LOCK, TIMER, UNKNOWN, CUT
from experiments.small_take_player.inputs import NS, MS100
from experiments.small_take_player.learn import memory


def tape(times, bids, spread=2):
    t=np.rint(np.asarray(times)*NS).astype("int64")
    b=np.array(bids,dtype="int64")
    a=b+spread
    return t,b,a,b-1,a+1,np.ones(len(b),dtype="int32")


def test_armed_floor_delayed_gap_can_lose_money():
    book=tape([0,.1,.25,.4,.5,1],[100,100,122,105,96,96])
    r=leg(*book,MS100,900_000_000,1,1,102,0,80,160,1)
    assert r.arm==250_000_000 and r.reason==LOCK
    assert r.trigger==400_000_000 and r.end==500_000_000 and r.cash==-6
    assert r.high==20 and r.low==-6 and r.dd==26


def test_timer_uses_wall_clock_and_short_side():
    book=tape([0,.1,.7,1.3],[100,100,93,84])
    r=leg(*book,MS100,NS,-1,1,100,0,80,20,0)
    assert (r.reason,r.trigger,r.end,r.cash)==(TIMER,NS,NS+MS100,5)


def test_stop_same_quote_overrides_discretionary_action():
    book=tape([0,.1,.3,.4,1],[100,100,15,14,14])
    state=first_state(*book[:3],book[-1],MS100,900_000_000,1,102)
    assert state[0]==0


def test_two_lot_basket_marks_full_size_and_keeps_absolute_deadline():
    book=tape([0,.1,.2,.3,.5,.8,.9,1.1],[100,100,80,80,91,94,95,95])
    hold=leg(*book,MS100,800_000_000,1,1,102,0,80,20,0)
    state=first_state(*book[:3],book[-1],MS100,800_000_000,1,102)
    result=intervention(*book,MS100,800_000_000,1,102,state[1],hold,2)
    # Add paid 82, sum paid 184. Two-lot bid averages 94 at the timer fill.
    assert result.reason==TIMER and result.end==900_000_000 and result.cash==4


def test_market_close_and_sequential_reverse():
    book=tape([0,.1,.2,.3,.4,.5,.6,1],[100,100,80,79,75,25,20,20])
    hold=leg(*book,MS100,900_000_000,1,1,102,0,80,20,0)
    for action,want,reason in [(0,-23,CUT),(1,30,TAKE)]:
        r=intervention(*book,MS100,900_000_000,1,102,200_000_000,hold,action)
        assert r.cash==want and r.reason==reason


def test_book_break_before_fill_is_unknown():
    book=tape([0,.1,.2,.3,1],[100,100,124,131,131])
    book[-1][3:]=2
    r=leg(*book,MS100,900_000_000,1,1,102,0,80,20,0)
    assert r.reason==UNKNOWN


@pytest.mark.parametrize("mode,expected",[(1,TIMER),(2,LOCK)])
def test_trailing_only_tightens(mode,expected):
    book=tape([0,.1,.2,.3,.4,.5,.8,1],[100,100,125,155,130,122,122,122])
    r=leg(*book,MS100,800_000_000,1,1,102,0,80,160,mode)
    assert r.reason==expected


def test_matured_experience_is_invariant_to_future_and_tied_publications():
    n=72
    clocks=np.arange(n,dtype="int64")*NS
    x=pd.DataFrame(dict(id=np.arange(n),relative=1,symbol="GC",scale=2,trend60=1.,signal_ns=clocks))
    y=x[["id","relative"]].assign(small_end=clocks//(2*NS)*(2*NS)+3*NS,
                                   small_reason=1,small_cash=np.arange(n,dtype=float))
    prefix=memory(x.iloc[:70].copy(),y.iloc[:70]).iloc[-1]
    complete=memory(x.copy(),y.sample(frac=1,random_state=9)).iloc[69]
    assert prefix.past_n==complete.past_n==64
    assert prefix.past_cash==complete.past_cash==np.arange(2,66).mean()
