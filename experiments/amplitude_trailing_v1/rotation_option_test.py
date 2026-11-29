import itertools

import numpy as np
import pytest

from experiments.amplitude_trailing_v1 import rotation_option as opt
from experiments.amplitude_trailing_v1 import rotation_play as p
from experiments.amplitude_trailing_v1.rotation_test import prepared,S


def setup():
    st,x,center,g=prepared()
    far=center.copy()
    # Far can earn twice the first trade's direct benefit, yet its much later
    # liquidation prevents a better nearby contact.
    far[0]=[1,2.,.1,2.3,.2,1.1*S,9*S]
    f=np.stack([center,center.copy(),far,far.copy()])
    teacher=np.zeros((5,p.P))
    teacher[3,-1]=.5  # center on every fresh future contact
    return st,x,f,g,teacher


def test_counterfactuals_price_opportunity_cost_of_target_time():
    st,x,f,g,teacher=setup()
    y=opt.options(st,x,f,g,1,np.zeros(15),True,teacher,.3,0)
    # SKIP earns +6 then -2. ENTER_CENTER earns -1,+2,-2. Far earns +2,-2.
    assert y==pytest.approx([4.,-5.,-4.,-1.,2.])
    teacher[3,-1]=-1
    teacher[4,-1]=-1
    y=opt.options(st,x,f,g,1,np.zeros(15),True,teacher,.3,0)
    assert y==pytest.approx([0.,-1.,2.,-1.,2.])


def test_mandatory_first_center_and_subsequent_far_only_when_requested():
    st,x,f,g,teacher=setup()
    model=np.zeros((5,p.P));model[0,-1]=.2;model[1,-1]=.5;model[2,-1]=1.
    a,tr,_,_=opt.play(st,x,f,g,opt.METHOD["value"],0.,True,-1,model,teacher,123,.3,0,False,True)
    assert list(tr[tr[:,5]>=2,5])==[2,3,3]
    assert list(tr[tr[:,5]>=2,2])==[0,2,3]
    assert a[14]==-1 and a[2]==3
    _,tr,_,_=opt.play(st,x,f,g,opt.METHOD["value"],0.,True,0,model,teacher,123,.3,0,False,True)
    assert all(tr[tr[:,5]>=2,5]==2)


def test_cash_and_fixed_controls_reconstruct_old_engine():
    st,x,f,g,teacher=setup()
    for m,old in [("cash","cash"),("first_only","first_only"),("always_center","take_all"),("always_far","take_all")]:
        b=2 if m=="always_far" else 0
        y=opt.play(st,x,f,g,opt.METHOD[m],0.,False,-1,teacher,teacher,77,.3,0,False,False)[0]
        ref=p.replay(st,x,f[b],g,p.POLICIES[old],0.,False,np.zeros((3,p.P)),77,.3,False,False)[0]
        assert y==pytest.approx(ref)


def test_joint_oracle_matches_enumerating_all_disjoint_order_and_target_choices():
    st,_,f,g,_=setup()
    sig=st[st[:,2]>=0]
    vals=[]
    for n in range(5):
        for rows in itertools.combinations(sig,n):
            for arms in itertools.product(range(2),repeat=n):
                allowed=all(rows[k+1][3]>=f[2*arms[k],rows[k][2],6]+S for k in range(n-1))
                if allowed:
                    vals.append([f[2*t,r[2],1] for t,r in zip(arms,rows)])
    net,count=opt.joint_ceiling(st,f,g,0)
    assert net==max(map(sum,vals))
    assert count==max(sum(v>0 for v in row) for row in vals)


def test_censor_changes_training_targets_not_fresh_decision():
    st,x,f,g,teacher=setup()
    m=np.zeros((5,p.P));m[1,-1]=.7
    a,tr,_,_=opt.play(st,x,f,g,opt.METHOD["value"],0.,False,-1,m,teacher,9,.3,0,False,True)
    f[0,0,0]=2.
    u,tr2,_,_=opt.play(st,x,f,g,opt.METHOD["value"],0.,False,-1,m,teacher,9,.3,0,False,True)
    assert np.array_equal(tr[:2],tr2[:2],equal_nan=True)
    assert a[0]==1 and u[0]==0
    y=opt.options(st,x,f,g,1,np.zeros(15),True,teacher,.3,0)
    assert np.isnan(y[1]) and np.isnan(y[3]) and np.isfinite(y[2])
