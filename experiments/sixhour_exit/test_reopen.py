import numpy as np
import pytest
from experiments.sixhour_exit.reopen import candidate,execute
from experiments.sixhour_exit.paths import NS,LAT
from experiments.sixhour_exit.test_exit import tape


def test_retest_waits_for_a_pullback_and_new_executable_high():
    d=tape([100,101.2,102.,101.1,102.0,102.2,103.,104.,105.])
    args=(d,0,7*NS,9*NS,1,100.,104.,1.,98.,.5)
    assert candidate(*args,False)==(NS,NS,1)
    assert candidate(*args,True)==(5*NS,5*NS,1)


def test_next_original_parent_is_an_observed_stop_and_does_not_cancel_an_inflight_fill():
    d=tape([100.,101.2,102.,103.,104.,105.]);signal=NS
    amount,end,why,entry=execute(d,signal,4*NS,signal+LAT//2,1,104.,2.,1.)
    assert end==signal+2*LAT and why==4 and amount==pytest.approx(-.1) and entry==pytest.approx(101.3)


def test_cross_before_entry_rejects_already_consumed_target():
    d=tape([100.,103.,104.,105.]);signal,_,reason=candidate(d,0,3*NS,4*NS,1,100.,102.,1.,98.,.5,False)
    assert signal==-1 and reason==3
