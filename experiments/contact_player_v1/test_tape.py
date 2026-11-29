"""Causal contact-to-response lifecycle, gaps and common entry checks."""
import numpy as np
import pandas as pd
from . import tape
from experiments.landmark_rules_v1 import engine

def make_q():
    mid=np.full(engine.SPAN,.20)
    return mid-.01,mid+.01,mid,np.ones(engine.SPAN,dtype=bool)

def test_first_clock_reaction_and_invalidation():
    _,_,mid,good=make_q()
    mid[0]=.20
    mid[1:14]=.21
    mid[13]=.25
    assert tape.first_contact(mid,good,0.,1.)[:2]==(0,1)
    assert tape.response(mid,good,0.,1.,0,1)==(-1,"expired")
    mid[12]=.25
    assert tape.response(mid,good,0.,1.,0,1)==(12,"confirmed")
    mid[1]=-.13
    assert tape.response(mid,good,0.,1.,0,1)==(-1,"invalidated")
    mid[1]=.49
    assert tape.response(mid,good,0.,1.,0,1)==(-1,"invalidated")
    assert tape.response(1-mid,good,0.,1.,0,-1)==(-1,"invalidated")

def test_gap_before_reaction_vs_gap_after_order():
    bid,ask,mid,good=q=make_q()
    good[1]=False
    assert tape.response(mid,good,0,1,0,1)==(-1,"gap")
    assert np.isnan(tape.leg("wait",q,-1,1,0,1,"gap")["wait_net"])
    assert tape.leg("now",q,0,1,0,1,"")["now_execution"]=="unknown_fill"
    good[1]=True
    good[2]=False
    now=tape.leg("now",q,0,1,0,1,"")
    assert now["now_execution"]=="unknown_exit" and now["now_entry_fill"]==1
    miss=tape.leg("wait",q,-1,1,0,1,"expired")
    assert miss["wait_execution"]=="no_order" and miss["wait_net"]==0

def test_sequential_reference_fill_and_payoff():
    bid,ask,mid,good=make_q()
    bid[2:]=.65
    ask[2:]=.67
    mid[2:]=.66
    trade=tape.leg("now",(bid,ask,mid,good),0,1,0,1,"")
    assert trade["now_exit_signal"]==2 and trade["now_exit_fill"]==3
    assert np.isclose(trade["now_net"],bid[3]-ask[1]-.30)
