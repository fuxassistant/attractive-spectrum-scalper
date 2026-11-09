import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import urlopen
import numpy as np
import pandas as pd
import pytest
from experiments.poi_null_audit_v1.server import Observer,Server,handler
from experiments.poi_null_audit_v1.study import MEMORY


@pytest.fixture
def observer(tmp_path):
    data=tmp_path/'study_v2';(data/'scenes').mkdir(parents=True)
    (data/'catalog.json').write_text(json.dumps(dict(config=dict(primary_race_ticks=20),scenes=[dict(id='one')])) )
    t0=1_000_000_000_000
    q=pd.DataFrame(dict(available_ns=t0+np.array([-10,0,0,5,120])*10**9,
        bid_nano=np.array([101,100,102,103,98])*10**9,ask_nano=np.array([101,100,102,103,98])*10**9+100_000_000,
        valid=True,epoch=0,source_ordinal=np.arange(5)))
    q.to_parquet(data/'scenes/one.parquet',index=False)
    row=dict(t_ns=t0,origin_index=1,origin_bid_nano=100*10**9,zone_low_nano=100*10**9,zone_high_nano=101*10**9,
        date='2026-08-25',approach_side=1,prior_visits=3,previous_dwell_seconds=20,absence_seconds=50,
        donor_known=False,donor_ns=-1,donor_price=0,y20_event_index=2,y20_event_ns=t0,y20_label=1,
        y20_horizon_known=True,y20_close_delta=-2,y20_mfe=3,y20_mae=-2)
    for c in MEMORY:row['foreign_'+c]=None
    (data/'scenes/one.json').write_text(json.dumps(dict(row=row,source_offset=0,path='real')))
    return Observer(tmp_path)


def test_same_nanosecond_future_ordinal_hidden(observer):
    initial=observer.state('one',0)
    assert initial['event'] is None and initial['horizon'] is None
    assert initial['chart'][-1]==[0,100]
    assert observer.state('one',1)['event']['label']=='UP_FIRST'


def test_future_price_and_outcome_poison_do_not_change_blind_state(observer):
    initial=observer.state('one',0);packet,q=observer.load('one')
    q.loc[2:,'bid_nano']=999*10**9;q.loc[2:,'ask_nano']=1000*10**9
    packet['row']['y20_label']=2;packet['row']['y20_close_delta']=899
    assert observer.state('one',0)==initial


def test_horizon_mark_separate_from_first_hit(observer):
    assert observer.state('one',119)['horizon'] is None
    state=observer.state('one',120)
    assert state['event']['label']=='UP_FIRST'
    assert state['horizon']['delta']==-2
    packet,_=observer.load('one');packet['row']['y20_horizon_known']=False
    assert observer.state('one',120)['horizon']==dict(known=False,delta=None,mfe=None,mae=None)


@pytest.mark.parametrize('seconds',[float('nan'),float('inf'),-1,121])
def test_bad_cursor_rejected(observer,seconds):
    with pytest.raises(ValueError):observer.state('one',seconds)


def test_http_private_paths_are_not_served(observer):
    server=Server(('127.0.0.1',0),handler(observer));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base='http://127.0.0.1:'+str(server.server_address[1])
    try:
        for path in ('/scenes/one.json','/../config.json','/study_v2/real.parquet'):
            with pytest.raises(HTTPError) as e:urlopen(base+path)
            assert e.value.code==404
        with urlopen(base+'/api/state?scene=one&seconds=0') as r:
            assert json.loads(r.read())['event'] is None
    finally:server.shutdown();server.server_close();thread.join()
