import itertools
import math
from fractions import Fraction
import numpy as np
import pytest
from spectrum.diagnostics.nulls import brownian_race,lattice_race,lattice_extension_survival,sign_flipped,round_barrier_to_grid


@pytest.mark.parametrize('up,down,steps',[(1,1,1),(1,2,4),(2,3,8),(4,2,9),(2,2,0)])
def test_lattice_against_exhaustive_paths(up,down,steps):
    counts=[0,0,0]
    for signs in itertools.product((-1,1),repeat=steps):
        p=0;label=2
        for s in signs:
            p+=s
            if p>=up:label=0;break
            if p<=-down:label=1;break
        counts[label]+=1
    assert lattice_race(up,down,steps)==tuple(float(Fraction(c,2**steps)) for c in counts)


def test_lattice_is_not_rounded_brownian():
    assert lattice_extension_survival(10,10)==pytest.approx((10/11)**10)
    assert abs(lattice_extension_survival(10,10)-math.exp(-1))>.01
    assert lattice_extension_survival(10000,10000)==pytest.approx(math.exp(-1),rel=.0001)
    assert round_barrier_to_grid(.11,.05)==pytest.approx(.15)


@pytest.mark.parametrize('seconds',[0,.01,1,10,10000])
def test_brownian_symmetry_and_conservation(seconds):
    up,down,none=brownian_race(1,1,.3,seconds)
    assert up==pytest.approx(down);assert up+down+none==pytest.approx(1)
    assert 0<=none<=1


def test_brownian_asymmetry_limit_and_scale():
    u,d,n=brownian_race(2,1,1,1e6)
    assert u==pytest.approx(1/3);assert d==pytest.approx(2/3);assert n==pytest.approx(0)
    assert np.asarray(brownian_race(2,1,.4,10))==pytest.approx(np.asarray(brownian_race(20,10,4,10)))
    assert brownian_race(1,1,0,100)==(0,0,1)


def test_sign_null_preserves_magnitudes_segments_and_prefix():
    p=np.array([100,102,101,999,120,121,125,123],np.int64)
    t=np.array([0,1,1,2,3,4,40,41],np.int64)
    good=np.array([1,1,1,0,1,1,1,1],bool);epoch=np.zeros(8,np.int64)
    got,seg=sign_flipped(p,t,good,epoch,seed=7,max_age_ns=30)
    assert got[0]==100 and got[4]==120 and got[6]==125
    assert seg.tolist()==[0,0,0,-1,1,1,2,2]
    for i in (1,2,5,7):assert abs(got[i]-got[i-1])==abs(p[i]-p[i-1])
    for k in range(1,9):
        assert np.array_equal(sign_flipped(p[:k],t[:k],good[:k],epoch[:k],seed=7,max_age_ns=30)[0],got[:k])
    poison=p.copy();poison[6:]=[2000,3000]
    assert np.array_equal(sign_flipped(poison,t,good,epoch,seed=7,max_age_ns=30)[0][:6],got[:6])


def test_epoch_break_and_bad_input():
    p=np.array([100,101,200,201]);t=np.arange(4,dtype=np.int64);v=np.ones(4,bool);e=np.array([0,0,1,1])
    x,s=sign_flipped(p,t,v,e);assert x[2]==200 and s[2]==1
    with pytest.raises(TypeError):sign_flipped(p.astype(float),t,v,e)
    with pytest.raises(ValueError):brownian_race(-1,1,.3,4)
    with pytest.raises(ValueError):lattice_race(True,1,2)
