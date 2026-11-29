import numpy as np
import pytest

from experiments.poi_contact_decision.data import NS
from experiments.poi_contact_decision.reaction import locate


def location(times,bids,side=1,entry=0,contact=1,level=103):
    t=np.rint(np.asarray(times)*NS).astype(np.int64)
    b=np.asarray(bids,dtype=np.int64)*NS
    a=b+NS
    if side<0:
        b,a=220*NS-a,220*NS-b
        level=220-level
    return locate(t,b,a,round(entry*NS),side,level*NS,contact)


@pytest.mark.parametrize("side",[1,-1])
def test_through_or_away_has_first_observed_sign(side):
    assert location([0,1,2,4],[100,103,105,100],side)==(0,2,1)
    assert location([0,1,2,4],[100,103,100,105],side)==(0,2,-1)


def test_jump_already_through_is_excluded():
    assert location([0,1,2],[100,106,101])==(1,-1,0)


def test_mandatory_barrier_at_first_through_preempts_decision():
    assert location([0,1,2],[100,103,109])==(2,-1,0)


def test_reaction_window_endpoint_is_inclusive():
    assert location([0,1,301,302],[100,103,105,101])==(0,2,1)
    assert location([0,1,301.01,302],[100,103,105,101])==(3,-1,0)


def test_timer_preempts_reaction_at_deadline():
    assert location([0,850,900,901],[100,103,105,104])==(2,-1,0)


def test_truncated_segment_censors_reaction():
    assert location([0,1,2],[100,103,103])==(4,-1,0)
