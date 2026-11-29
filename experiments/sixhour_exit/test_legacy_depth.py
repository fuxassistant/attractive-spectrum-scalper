import numpy as np
from experiments.sixhour_exit.legacy_depth import display_at
from experiments.sixhour_exit.legacy_pending_depth import effective_at


def snapshot(records,cuts):
    arr=np.array(records,dtype=[('a','U1'),('s','U1'),('p','i8'),('q','i8'),('id','i8'),('flags','u1')])
    return display_at(np.array([ord(x) for x in arr['a']],np.uint8),np.array([ord(x) for x in arr['s']],np.uint8),
        arr['p'],arr['q'],arr['id'],arr['flags'],np.asarray(cuts,np.int64))


def test_scan_finds_distinct_second_price_or_another_contract_already_on_best():
    rows=[('R','N',0,0,0,32),('A','B',99,4,1,0),('A','B',100,1,2,0),('A','A',101,2,3,0),('A','A',108,2,4,128),
          ('M','B',100,2,2,128),('C','A',101,1,3,128),('F','A',101,1,3,128)]
    got=snapshot(rows,[4,5,6,7])
    assert got[:,4:6].tolist()==[[99,101],[100,101],[100,108],[100,108]]
    assert got[0,:4].tolist()==[100,101,1,2] and got[-1,:4].tolist()==[100,101,2,1]


def test_reset_and_bad_book_stop_admission_until_explicit_new_snapshot():
    rows=[('R','N',0,0,0,32),('A','B',100,1,2,128),('A','A',101,1,3,4),('R','N',0,0,0,128),
          ('A','B',100,1,4,128),('R','N',0,0,0,32),('A','A',110,4,5,128)]
    got=snapshot(rows,[1,2,4,6])
    assert got[:,6].tolist()==[1,0,0,1] and got[:,7].tolist()==[1,1,2,3]
    assert got[1,4:6].tolist()==[-1,-1] and got[-1,5]==110


def test_published_fill_at_matched_resting_price_reduces_available_lots_exactly_once():
    # Full displayed best has two lots; one already executed F must not be swept again.
    action=np.array([ord(c) for c in 'RAAFFCM'],np.uint8)
    side=np.array([ord(c) for c in 'NBBBBBB'],np.uint8)
    price=np.array([0,99,100,101,100,100,100],np.int64)
    size=np.array([0,4,2,1,1,1,2],np.int64);ids=np.array([0,1,2,2,2,2,2],np.int64)
    got=effective_at(action,side,price,size,ids,np.array([2,3,4,5,6],np.int64))
    assert got[:,2].tolist()==[2,2,1,1,2]
    assert got[:,4].tolist()==[100,100,99,99,100]
