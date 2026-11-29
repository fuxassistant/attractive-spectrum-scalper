from types import SimpleNamespace
import numpy as np
from .staged_size import outcome
from experiments.landmark_level_routes.paths import NS


def test_add_sent_before_contact_is_filled_even_when_exit_is_already_in_transit():
    t=np.array([0,100,1000,1050,1100,1150,2000],dtype=np.int64)*1_000_000
    bid=np.array([1000,1000,980,1010,1016,1019,1020])
    data=(t,t,bid,bid+2,np.ones(len(t),dtype=np.int64))
    r=SimpleNamespace(id="x",day="x",split="x",signal=0,deadline_ns=2*NS,side=1,center=101.5)
    out={p["policy"]:p for p in outcome(data,r,4.,"synthetic")}
    assert out["adverse"]["added"] and out["adverse"]["in_flight"]
    assert np.isclose(out["adverse"]["pnl"],(1.7+2*.1)/3)
