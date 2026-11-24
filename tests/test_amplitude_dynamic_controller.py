import numpy as np
from experiments.amplitude_trailing_v1.dynamic_engine import NS, _run, rule_menu, FIELDS


def run(times, marks, rule, support=20, stop=-12, target=100):
    return _run(np.rint(np.array(times)*NS).astype("int64"),np.array(marks,np.int32),
                support*NS,20*NS,10.,stop,target,np.array(rule,dtype="float64"),NS//10,3.)


def test_cash_protection_fills_at_observed_overshoot():
    row=run([0,1,3,3.08,3.1],[-2,13,6,-6,-4],[1,.35,.35,2,10,0])
    assert row[0]==1 and row[1]==-.7 and row[4]==3.1
    assert row[5:8]==(1.,12.,10.)


def test_in_flight_rejection_retains_older_boundary():
    row=run([0,1,2.1,3,4,5],[-2,12,5,2,1,0],[1,.35,.35,2,10,0])
    assert row[5:8]==(0.,7.,-12.)


def test_later_prices_cannot_modify_result_after_exit_and_missing_stays_unknown():
    args=([0,1,1.08,1.2],[-1,-14,-20,30],[0,0,0,2,10,-1])
    early=run(*args)
    extended=run(args[0]+[10],args[1]+[1000],args[2])
    assert early==extended
    assert early[1]==-2.3 and early[5:8]==(0.,4.,-12.)
    partial=run([0,1],[-2,3],args[2],support=1)
    assert partial[0]==0 and np.isnan(partial[1])


def test_trailing_ratchets_up_and_later_cannot_loosen():
    rule=[1,.35,.65,2,10,-1]
    ends=[(2.5,[0,1,2.5],[-1,13,13]),(4.5,[0,1,3,4.5],[-1,13,17,15]),
          (7,[0,1,3,5,6,7],[-1,13,17,15,13,12])]
    levels=[run(t,m,rule,support=end)[-1] for end,t,m in ends]
    assert levels==[7,11,11]
    menu=rule_menu()
    assert menu[FIELDS].drop_duplicates().shape[0]==len(menu)
