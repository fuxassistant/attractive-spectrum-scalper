import numpy as np
import pandas as pd
import pytest
from spectrum.market import queue
from experiments.sixhour_exit import priority
from experiments.sixhour_exit.passive_cancel import first_streak


def test_persistent_warning_uses_earliest_known_timer_and_resets_at_an_interruption():
    at=np.array([0,100,210,320,590])
    assert first_streak(at,np.array([False,True,False,True,False]),600,250)==570
    assert first_streak(at,np.array([False,True,False,True,False]),600,300)==-1


@pytest.mark.parametrize('race',[False,True])
def test_replacing_to_back_loses_old_execution_and_cancel_race_does_not_double_trade(tmp_path,monkeypatch,race):
    ns=10**9;lat=100_000_000;clock=15*ns+lat;fill=clock+50_000_000 if race else 20*ns
    directory=tmp_path/'orders';pending=tmp_path/'pending';output=tmp_path/'out'
    for path in (directory,pending,output/'days'):path.mkdir(parents=True)
    monkeypatch.setattr(priority,'DAYS',directory);monkeypatch.setattr(priority,'QDIR',pending);monkeypatch.setattr(priority,'ROOT',output)
    # A different bid joined after our original arrival and before priority is surrendered.
    t=np.array([0,2*ns,10*ns,15*ns,fill,fill,30*ns,45*ns,60*ns,62*ns],np.int64)
    cols=dict(ts=t,action=np.array(list(map(ord,'RAAATFAAAA')),np.uint8),side=np.array(list(map(ord,'NBBBBBBAAA')),np.uint8),
        price=np.array([0,100,95,96,100,100,96,103,104,105],np.int64)*ns,size=np.ones(len(t),np.int64),
        order_id=np.array([0,5,2,3,98,5,6,7,8,9],np.int64),flags=np.full(len(t),128,np.uint8))
    qt=np.unique(t);data=(qt,qt,np.full(len(qt),1000,np.int32),np.full(len(qt),1002,np.int32),np.zeros(len(qt),np.int32))
    monkeypatch.setattr(priority,'tape',lambda _:data)
    original=queue.probe(cols,[lat+1],[1],[100*ns],[60*ns+2*lat])
    assert original[0][0]==queue.FILLED and original[1][0]==fill
    day='2026-04-01'
    pd.DataFrame([dict(id='x',ttl=15,depth=0.,center=105.,first_contact=-1,ahead=0,post_spread=.2,signal_room=5.,
        arrival=lat,fill=fill if race else -1,cancel_effective=clock+lat)]).to_parquet(directory/(day+'.parquet'))
    pd.DataFrame([dict(id='x',method_depth=0.,day=day,split='cal',signal=0,eligible=True,side=1,prob=.7,decision_ns=clock,
        keep_status='filled',keep_end=50*ns,keep=1.,limit=100.,deadline=61*ns,race=race,
        cancel_status='filled' if race else 'cancelled',cancel=1. if race else 0.,cancel_end=50*ns if race else clock+lat)]).to_parquet(pending/(day+'.parquet'))
    priority.one(day,cols);out=pd.read_parquet(output/'days'/(day+'.parquet')).set_index('mode')
    assert out.at['priority_only','status']=='cancelled' and out.at['priority_only','new_ahead']==1
    assert out.at['resend','status']==('filled' if race else 'cancelled')
    assert bool(out.at['resend','posted'])!=race
