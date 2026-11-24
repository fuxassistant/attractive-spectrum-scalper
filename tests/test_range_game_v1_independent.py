import numpy as np
import pytest

from experiments.range_game_v1.audit import audit_slot


def fixture():
    slot={"opens":np.array([10.,11.,9.]),"lower":np.array([9.,9.]),"upper":np.array([11.,11.]),
          "touch":np.array([1,-1]),"valid":np.array([True,True])}
    legs=[dict(entry=0,exit=1,side=1,entry_price=10.,exit_price=11.,net=.5,gross=1.,stop=8.8),
          dict(entry=1,exit=2,side=-1,entry_price=11.,exit_price=9.,net=1.5,gross=2.,stop=11.2)]
    return slot,dict(n=2,unknown=0,net=2.,trades=legs)


def test_simultaneous_reversal_prices_and_two_roundtrips():
    slot,book=fixture()
    assert audit_slot(slot,0,book)["switches"]==1


@pytest.mark.parametrize("field",["stop","net","entry_price"])
def test_independent_audit_rejects_mutated_reversal_fill(field):
    slot,book=fixture()
    book["trades"][1][field]+=.5
    with pytest.raises(AssertionError):
        audit_slot(slot,0,book)

def test_grades_mark_the_drawdown_in_the_intermediate_close():
    from types import SimpleNamespace
    from experiments.range_game_v1.audit import grade_legs
    slot={"opens":np.array([10.,10.,11.]),"signal_close":np.array([10.,9.60,11.]),
          "lower":np.array([9.,9.,9.]),"upper":np.array([11.,11.,11.])}
    strict,favorable,mae,giveback=grade_legs(SimpleNamespace(entry=0,exit=2,side=1,net=.5),slot)
    assert not strict and favorable and mae==pytest.approx(.4) and giveback==pytest.approx(.4)
