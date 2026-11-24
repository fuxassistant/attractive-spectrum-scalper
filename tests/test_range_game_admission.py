import numpy as np
from experiments.range_game_v1.admission import _labels,_gates,_choose


def test_confirm_activation_then_offer_only_later_touch():
    p=np.zeros((2,120))
    p[:,3:5]=.9
    touch=np.zeros_like(p,dtype=int)
    touch[0,[4,6]]=1
    touch[1,11]=1
    valid=np.ones_like(p,dtype=bool)
    first,onset=_gates(p,valid,touch,.8)
    activation,entries=_choose(first,onset,np.ones_like(p),0)
    assert list(activation)==[4,4]
    assert list(entries)==[6,-1]
    valid[0,5]=False
    _,onset=_gates(p,valid,touch,.8)
    assert (onset[0]==-1).all()


def test_future_double_swing_is_activity_but_one_way_cross_is_not():
    valid=np.ones(120,dtype=bool)
    touch=np.zeros(120,dtype=int)
    touch[0]=1
    lo=np.zeros(120)
    hi=np.ones(120)*4
    close=np.ones(120)*2
    close[:16]=[.5]*5+[3.5]*5+[.5]*6
    opens=np.r_[close,close[-1]].copy()
    opens[0]=.6
    opens[5]=3.7
    a,e=_labels(valid,touch,lo,hi,close,opens)
    assert a[0]==1 and np.isclose(e[0],3.7-.6-.5)
    close[10:16]=3.5
    assert _labels(valid,touch,lo,hi,close,opens)[0][0]==0
    opens[4]=np.nan
    a,e=_labels(valid,touch,lo,hi,close,opens)
    assert not np.isfinite(a[0]) and not np.isfinite(e[0])
