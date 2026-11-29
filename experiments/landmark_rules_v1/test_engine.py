"""Regression checks for same-quote flips, gap handling and delayed-confirmation signals."""
import numpy as np
from experiments.landmark_rules_v1.engine import simulate,structure,SPAN


def path(prices,rule="far",confirm=False,gap=None):
    mid=np.full(SPAN,prices[-1],dtype=float)
    mid[:len(prices)]=prices
    valid=np.ones(SPAN,bool)
    if gap is not None:
        valid[gap]=False
    return simulate(mid-.05,mid+.05,mid,valid,90.,100.,.22,confirm,.78,.12,240,rule=="flip",False)


def test_alternating_flip_pays_each_roundtrip():
    t,unknown=path([91.,91.,99.,99.,91.,91.,99.,99.,91.,91.],"flip")
    assert not unknown and len(t)==4
    np.testing.assert_array_equal(t[:,0],[1,-1,1,-1])
    np.testing.assert_array_equal(t[:-1,4],t[1:,2])
    np.testing.assert_allclose(t[:-1,6],t[1:,5])
    np.testing.assert_allclose(t[:,8],np.full(4,7.6))


def test_pending_or_open_gap_censors_and_empty_gap_terminates():
    assert path([91.,91.],gap=1)[1]==1
    assert path([91.,91.],gap=2)[1]==1
    tr,unknown=path([95.,91.],gap=0)
    assert not unknown and not len(tr)


def test_confirm_back_inward_and_no_fill_at_decision_mark():
    t,unknown=path([91.,91.,93.,94.,99.,99.],confirm=True)
    assert not unknown and len(t)==1
    assert tuple(t[0,1:5])==(2,3,4,5)
    np.testing.assert_allclose(t[0,5:7],[94.05,98.95])


def test_structure_maturity_and_censorship():
    good=np.ones(SPAN,bool)
    m=np.full(SPAN,95.)
    m[:3]=[91.,99.,91.]
    good[3:]=False
    assert structure(m,good,90.,100.)[0]==1.
    good[2]=False
    assert np.isnan(structure(m,good,90.,100.)[0])
    m[0]=87.
    assert structure(m,good,90.,100.)[0]==0.
