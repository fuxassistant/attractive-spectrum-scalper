import numpy as np

from experiments.amplitude_trailing_v1.spot_longlife_pilot import one_path,order,process


def bars(prices):
    p=np.asarray(prices,float)
    return np.c_[p,p+.01,p-.01,p,np.ones(len(p))]


def test_visit_order_trips_are_distinct_and_do_not_repaint_when_future_disappears():
    raw=bars([100.5]*121);first=[100.1,100.5,100.91,100.5,100.11,100.5,100.9,100.5,100.1]
    raw[:len(first)]=bars(first);event=one_path(raw,100.5,100.,101.,.2)
    assert event[:7]==(1,0,2,4,6,8,2) and event[7]==0
    raw[5:]=np.nan;partial=one_path(raw,100.5,100.,101.,.2)
    assert partial[:4]==event[:4] and partial[5]==-1 and partial[8:10]==(5,3)


def test_confirmed_break_prevents_later_admissions_and_gap_after_admission_clock_is_known_wait():
    raw=bars([100.5,100.1,100.9,99.79,99.78]+[100.1,100.95]*58)
    e=one_path(raw,100.5,100.,101.,.2);assert e[8:10]==(5,1) and e[3]<0
    assert order(raw,1,-1,100.,101.,112,3)[0]==0
    assert order(raw,1,-1,100.,101.,100,3)[0]==2


def test_next_open_fills_and_known_exit_remains_known_after_gap():
    raw=bars([100.2]*121);raw[2]=bars([100.1])[0];raw[3]=bars([100.75])[0];raw[4]=bars([100.65])[0];raw[5:]=np.nan
    ex=order(raw,1,1,100.,101.,5,3)
    assert ex[0]==1 and ex[4:]==(2,4,2) and np.isclose(ex[1],.05)


def test_fixed_birth_geometry_uses_only_prebirth_history():
    raw=bars(np.full(240,100.5));raw[:48]=bars([100.,101.]*23+[100.2,100.5]);admit=process(raw,np.array([48]))
    raw[48:]=bars([400.]*192);shocked=process(raw,np.array([48]))
    np.testing.assert_array_equal(admit[:,:4],shocked[:,:4]);assert admit[0,0]==0 and shocked[0,13]==2
