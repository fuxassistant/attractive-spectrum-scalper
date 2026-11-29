import itertools

import numpy as np
import pytest

from experiments.amplitude_trailing_v1 import rotation_data as data
from experiments.amplitude_trailing_v1 import rotation_play as play

S=data.NS


def prepared():
    # Confirmations at 1, 6, 8 and 13 s. A release at 5 s is reachable after
    # the first fill. The contact at 6 s began before that release.
    rows=np.array([[0,1,-1,-1,0,1],[1,1,0,0,1,1],[5,0,-1,-1,0,1],
                   [6,1,1,3,-1,1],[8,1,2,7,1,1],[11,0,-1,-1,0,1],
                   [13,1,3,12,-1,1],[15,0,-1,-1,0,1]],dtype=np.int64)
    rows[:,0]*=S
    rows[:,3]=np.where(rows[:,3]>=0,rows[:,3]*S,-1)
    x=np.zeros((len(rows),len(play.SCOLS)))
    x[:,0]=.5; x[:,4]=1.
    g=np.array([20,4,1200*S,1200*S,1,4,1,2,0,1,1.])
    f=np.array([[1,-1,1.1,.3,1.2,1.1*S,4*S],[1,6.,.1,6.3,.5,6.1*S,9*S],
                [1,2.,.5,3.,1.,8.1*S,10*S],[1,-2.,1.8,.1,1.9,13.1*S,14*S]])
    return rows,x,f,g


def run(p="take_all",**kwargs):
    st,x,f,g=prepared()
    return play.replay(st,x,kwargs.get("f",f),kwargs.get("g",g),play.POLICIES[p],0.,False,
                       np.zeros((3,play.P)),782,.30,kwargs.get("collect",False),True)


def test_post_exit_clock_reachable_only_from_own_exit():
    y,tr,_,_=run()
    a=dict(zip(play.OUTPUT,y))
    assert a["fills"]==3 and a["banked_net"]==pytest.approx(-1.)
    assert tr[tr[:,1]==6*S,4]==0
    assert list(tr[tr[:,5]==2,2])==[0,2,3]
    assert a["drawdown"]==pytest.approx(2.8)
    assert a["lowest_equity"]==pytest.approx(-1.8)
    z,tr,_,_=run("first_loss")
    assert z[1]==-1 and z[7]==1 and tr[-1,1]==5*S
    assert z[12]==5 and z[13]==1


def test_unsupported_tail_includes_banked_but_not_imputed_in_account():
    _,_,f,g=prepared()
    g[3]=70*S
    y,_,_,_=run(g=g)
    assert y[0]==0 and y[13]==3 and y[1]==-1
    assert run("first_only",g=g)[0][0]==1
    f[0,0]=2
    y,_,_,_=run(f=f)
    assert y[0]==0 and y[13]==4 and y[2]==0


def test_exact_interval_ceiling_matches_exhaustive_compatible_subsets():
    st,_,f,g=prepared()
    result,m,n=play.hindsight(st,f,g)
    sig=st[st[:,2]>=0]
    eligible=[]
    for k in range(5):
        for sub in itertools.combinations(sig,k):
            if all(b[3]>=f[int(a[2]),6]+S for a,b in zip(sub,sub[1:])):
                eligible.append([f[int(a[2]),1] for a in sub])
    assert result==max(map(sum,eligible))==6.
    assert m==max(sum(x>0 for x in r) for r in eligible)==1
    assert n==4


def test_collector_targets_follow_paired_future_client_and_exclude_unknown():
    st,_,f,g=prepared()
    y=play.labels(st,f,g,1,0,4,True)
    # Skip the first loses access to overlapping third signal via the second.
    assert y==pytest.approx([4.,-5.,-1.])
    f[1,0]=2
    y=play.labels(st,f,g,1,0,4,True)
    assert np.isnan(y[0]) and np.isnan(y[1]) and y[2]==-1.


def test_contact_is_armed_then_reclaims_and_ambiguous_timestamp_is_final():
    t=np.array([0,1,2,2,3,4,5,6,7,8,9,10])*S
    mid=np.array([5.,4.,.5,4.,1.,2.6,3.,2.,1.,3.,5.,1.])+100
    events=data.contacts(t,mid-.1,mid+.1,0,11*S,100.,10.,.15,.12,.4,.25,120*S)
    assert [(v[0],v[1],v[2]) for v in events]==[(5*S,3*S,1)]
    mid[6:]=[95.,100.,101.,103.,105.,101.]
    events=data.contacts(t,mid-.1,mid+.1,0,11*S,100.,10.,.15,.12,.4,.25,120*S)
    assert events==[]


def test_schedule_preassigned_budget_and_slot_never_recycled():
    a=data.schedule("2025-10-01")
    assert a==data.schedule("2025-10-01")
    assert len({((e-s)//60,b) for s,e,b in a[:9]})==9
    assert all(s==prev_e+60 for (_,prev_e,_),(s,_,_) in zip(a,a[1:]))
    assert a[-1][1]<=20*3600+30*60


def test_trade_is_clipped_to_slot_end_and_unknown_crossing_gap():
    t=np.arange(8,dtype=np.int64)*S
    bid=np.array([103,103,103,103,102.8,102.5,102.2,102.])+0.
    tape=(t,bid,bid+.2)
    r=data.native_trade(tape,2*S,2,1,100.,20.,.5,5*S,100,.3,data.CFG)
    assert r["reason"]==7 and r["exit_ns"]==5*S and r["net"]==pytest.approx(-1.)
    r=data.native_trade(tuple(a[:4] for a in tape),2*S,2,1,100.,20.,.5,5*S,100,.3,data.CFG)
    assert r["status"]==2 and np.isnan(r["net"])


def test_half_tick_target_uses_rational_ties_to_even_independent_of_binary_spelling():
    a=data.bracket(1,4235.299999999999,2.300000000001,.50,.10)
    b=data.bracket(1,4235.3,2.3,.50,.10)
    assert a==b and a[1]==4236.4
    assert data.bracket(-1,4235.3,2.3,.50,.10)[1]==4236.4
    assert data._even_round(5,2)==2 and data._even_round(7,2)==4


def test_future_prices_only_change_diagnostic_labels():
    st,x,f,g=prepared()
    _,trace,_,_=run("first_only")
    f[:,1]*=3
    _,tr2,_,_=run("first_only",f=f)
    assert np.array_equal(trace[:2,:],tr2[:2,:],equal_nan=True)
    assert trace[-1,5]==tr2[-1,5]==1
