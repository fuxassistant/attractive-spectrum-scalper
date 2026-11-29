"""Reconcile jump, entry-transit contact and feed interruption with the old contact rule."""
import json
import numpy as np
import pandas as pd
from experiments.sixhour_lab.day_budget import simulate
from experiments.sixhour_lab.profiles import routes
from experiments.poi_reversal_cost.contact import exit_contact
from .native_peer_audit import Market,AUD,NS


def frame(t,b,a,epoch=None):
    n=len(t)
    return pd.DataFrame(dict(available_ns=np.array(t,dtype="int64"),bid_nano=np.array(b,dtype="int64")*100_000_000,
                             ask_nano=np.array(a,dtype="int64")*100_000_000,bid_size=np.ones(n),ask_size=np.ones(n),
                             epoch=np.zeros(n,dtype="int64") if epoch is None else epoch,valid=np.ones(n,bool)))


def run():
    AUD.mkdir(exist_ok=True)
    cases=[
        ("contact_in_transit",frame([0,30_000_000,80_000_000,150_000_000,210_000_000,NS,2*NS],
                                     [960,999,1000,1012,1012,1012,1012],[962,1001,1012,1014,1014,1014,1014]),100.,.8,np.inf),
        ("stop_gap",frame([0,NS//10,NS,11*NS//10,2*NS,3*NS],[1000,1000,930,925,925,925],
                           [1002,1002,932,927,927,927]),105.,np.inf,4.),
        ("epoch_in_exit_transit",frame([0,NS//10,NS,11*NS//10,2*NS,3*NS],[1000,1000,930,925,925,925],
                                        [1002,1002,932,927,927,927],[0,0,0,1,1,1]),105.,np.inf,4.),
        ("negative_mid_contact",frame([0,NS//10,NS,11*NS//10,2*NS,3*NS],[998,998,999,997,997,997],
                                       [1002,1002,1041,1043,1043,1043]),102.,np.inf,np.inf),
        ("literal_edge_first",frame([0,NS//10,NS,11*NS//10,15*NS//10,16*NS//10,2*NS,3*NS],
                                     [998,998,1021,1021,978,977,977,977],[1002,1002,1023,1023,980,979,979,979]),102.5,np.inf,2.)]
    rows=[]
    for case,q,center,budget,cap in cases:
        m=Market(q)
        t=q.available_ns.to_numpy()
        bid=(q.bid_nano.to_numpy()//100_000_000).astype(int);ask=(q.ask_nano.to_numpy()//100_000_000).astype(int)
        seg=q.epoch.to_numpy()+1
        data=(t,t,bid,ask,seg)
        deadline=2*NS if t[-1]>=3*NS else NS
        offers=pd.DataFrame([dict(id="synthetic",side=1,signal=0,center=center,deadline_ns=deadline)])
        independent,_=m.daily(offers,budget,False,cap)
        got=simulate(data,np.array([0]),np.array([1]),np.array([center]),np.array([deadline]),budget,False,cap)
        actual=dict(zip(("net","orders","high","draw","lowest","halt","overshoot"),got))
        known=all(np.isclose(actual[k],val,equal_nan=True) for k,val in independent.items())
        legacy=exit_contact(data,0,deadline,1,center,cap)
        literal=m.profile(0,1,center,deadline,2,True)
        relative=m.profile(0,1,center,deadline,2,False)
        parent=routes(data,0,1,center,deadline)
        rows.append(dict(case=case,independent=independent,day_budget=actual,budget_match=bool(known),
                         legacy_cash=float(legacy[0]),legacy_status=int(legacy[2]),legacy_end=int(legacy[1]),
                         literal_profile=float(literal[0]),relative_profile=float(relative[0]),
                         profile_back2=float(parent["back2"]),market=q[["available_ns","bid_nano","ask_nano","epoch"]].to_dict("records")))
    def safe(x):
        if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
        if isinstance(x,list):return [safe(v) for v in x]
        if isinstance(x,np.generic):return safe(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    (AUD/"synthetic.json").write_text(json.dumps(safe(rows),indent=2,allow_nan=False),encoding="utf8")
    print([(r["case"],r["budget_match"],r["independent"]["net"],r["legacy_cash"]) for r in rows])


if __name__=="__main__":
    run()
