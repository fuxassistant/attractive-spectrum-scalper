import numpy as np
from .target_room import target_fraction
from .early_book import signals,IX
from experiments.landmark_rules_v1 import context

def test_executable_room_and_mirroring():
    assert target_fraction(0,1,1,-.2,.05,0) is None
    assert target_fraction(0,1,1,.4,.75,0) is None
    long=target_fraction(0,2,1,.38,.79,.5)
    short=target_fraction(0,2,-1,2-.79,2-.38,.5)
    assert long>.5 and np.isclose(long,short)

def test_missing_quote_keeps_unresolved():
    b=np.ones(14)*.15
    a=b+.10
    good=np.ones(14,bool)
    good[2]=False
    x=np.zeros((len(b),len(context.FEATURES)))
    found,gap=signals(dict(x=x,valid=good),0,(b,a,(b+a)/2,good),0,1,0,1)
    assert found=={"immediate":0} and gap
