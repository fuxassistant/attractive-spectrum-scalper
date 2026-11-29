import numpy as np
import pandas as pd
from experiments.contact_player_v1.learn import choose_response, choose_touch, fit_actor, policy_cash


def toy():
    rng=np.random.default_rng(404)
    records=[]
    for day in ("2026-08-03","2026-08-04","2026-08-05","2026-08-06","2026-08-26","2026-08-27"):
        for i in range(25):
            z,r=rng.normal(size=2)
            records.append(dict(anchor_ns=len(records),date=day,touch=z,reply=r,
                                wait_state="confirmed",now_net=z*0.3,wait_net=r))
    return pd.DataFrame(records)


def test_gate_visibility_and_crossfit_chronology():
    d=toy()
    model=fit_actor(d[d.date<"2026-08-26"],d[d.date=="2026-08-26"],["touch"],["touch","reply"])
    assert all(f["prior_last"]<f["date"] for f in model["folds"])
    assert model["wait"]["active"]["n"]==75
    later=d[d.date=="2026-08-27"]
    a,p,q=choose_touch(model,later[["touch"]],"active")
    b,u,v=choose_touch(model,later.assign(reply=-900,wait_state="gap",wait_net=109),"active")
    for x,y in ((a,b),(p,u),(q,v)):
        np.testing.assert_array_equal(x,y)
    a,p=choose_response(model,later[["touch","reply"]],"positive")
    b,q=choose_response(model,later.assign(wait_net=-50,now_net=500),"positive")
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(p,q)


def test_censor_only_what_the_chosen_action_needs():
    f=pd.DataFrame(dict(wait_state=["gap","confirmed","confirmed","expired","gap","invalidated"],
                        wait_net=[np.nan,np.nan,np.nan,0.,np.nan,0.],
                        now_net=[-1.,-1.,2.,-3.,np.nan,3.]))
    a=np.array(["wait","wait","wait","wait","skip","now"])
    yes=np.array([True,False,True,False,True,False])
    result=policy_cash(f,a,yes)
    np.testing.assert_allclose(result["cash"],[np.nan,0.,np.nan,0.,0.,3.],equal_nan=True)
    np.testing.assert_array_equal(result["order"],[False,False,True,False,False,True])
