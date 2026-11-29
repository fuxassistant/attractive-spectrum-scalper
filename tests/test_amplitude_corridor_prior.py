import numpy as np

from experiments.amplitude_trailing_v1.corridor_prior import (
    PRIOR,STATE_COUNT,STATE_GLOBAL,date_cells,decisions,fit,random_actions)


def test_prior_uses_distinct_days_and_ridge_center_then_recovers_planted_action():
    narm=len(PRIOR)
    states=np.array([2]*90+[1]*2)
    supported=np.ones((len(states),narm),dtype=bool)
    target=np.zeros((len(states),narm));target[:,1]=.06;target[:,2]=.03;target[:,4]=.56
    daily=date_cells(states,supported,target)
    assert np.isclose(daily[1,4],daily[2,4])
    p,n,mean,se,anchor,penalty=fit([daily]); assert n[1,4]==1 and n[2,4]==1
    assert np.isclose(anchor[1],.05) and p['combined'][1,4] < p['plain'][1,4]
    assert penalty[1,4]>penalty[1,1]>0 and p['combined'][1,0]==0
    many=fit([daily]*40);q,n2=many[:2]
    assert n2[1,4]==40 and many[-1][1,4]<penalty[1,4]
    assert np.argmax(q['combined'][1])==4


def test_forecasts_only_have_visible_arms_and_matched_null_shares_the_exact_send_clock():
    narm=len(PRIOR);scores=np.zeros((STATE_COUNT+1,narm));scores[STATE_GLOBAL,:]=0
    scores[2,3]=1;scores[2,4]=2;scores[2,0]=0
    feas=np.zeros((3,narm),bool);feas[:,0]=True;feas[1,3]=True;feas[2,3:5]=True
    when=np.array([900,1080,1260])*10**9
    d=decisions('2026-01-02',when,np.repeat(2,3),feas,{'combined':scores},np.ones_like(scores,dtype=int))
    assert d.combined.tolist()==[0,3,4] and d.forced_combined.tolist()==[0,3,4]
    r=random_actions(feas,(d.combined>0).to_numpy(),'2026-01-02')
    assert np.all(r[:,0]==0) and np.all(r[:,1]==3) and set(r[:,2])=={3,4}
    assert np.array_equal(r,random_actions(feas,(d.combined>0).to_numpy(),'2026-01-02'))
