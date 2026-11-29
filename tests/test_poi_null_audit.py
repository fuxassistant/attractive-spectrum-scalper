import numpy as np
import pandas as pd
import pytest
from experiments.poi_null_audit_v1.race import races
from experiments.poi_null_audit_v1.study import foreign_memory,MEMORY,seed_for_day


def tape(values,times=None,valid=None):
    n=len(values);p=np.rint(np.array(values)*1e9).astype(np.int64)
    return pd.DataFrame(dict(available_ns=np.rint(np.array(times if times is not None else np.arange(n))*1e9).astype(np.int64),
        bid_nano=p,ask_nano=p+100_000_000,valid=np.ones(n,bool) if valid is None else valid,
        epoch=np.zeros(n,np.int64),source_ordinal=np.arange(n)))


@pytest.mark.parametrize('values,label', [([100,101,99],1),([100,99,101],2),([100,100.2,100.4],0)])
def test_race_exact_native_order(values,label):
    q=tape(values);r=races(q,[0],distance_ticks=10,horizon_seconds=2)
    assert r['label'][0]==label and r['horizon_known'][0]
    reverse=tape([200-v for v in values]);rr=races(reverse,[0],distance_ticks=10,horizon_seconds=2)
    assert rr['label'][0]==({1:2,2:1,0:0}[label])
    assert rr['close_delta'][0]==pytest.approx(-r['close_delta'][0])


def test_future_prefix_equal_timestamp_and_poison():
    q=tape([100,101,98],[0,0,2]);r=races(q,[0],distance_ticks=10,horizon_seconds=1,coverage_end_ns=1_000_000_000)
    assert r['label'][0]==1 and r['event_index'][0]==1
    q.loc[2,'bid_nano']=200_000_000_000
    assert races(q,[0],distance_ticks=10,horizon_seconds=1,coverage_end_ns=1_000_000_000)['label'][0]==1


def test_censor_does_not_erase_observed_first_hit():
    q=tape([100,101,102],[0,1,31])
    r=races(q,[0],distance_ticks=10,horizon_seconds=32)
    assert r['label'][0]==1 and not r['horizon_known'][0]
    r=races(q,[0],distance_ticks=40,horizon_seconds=32)
    assert r['label'][0]==3 and not r['horizon_known'][0]


@pytest.mark.parametrize('kind',['invalid','epoch','coverage'])
def test_unknown_is_not_timeout(kind):
    q=tape([100,100.1,102])
    if kind=='invalid':q.loc[1,'valid']=False
    if kind=='epoch':q.loc[1:,'epoch']=1
    r=races(q,[0],distance_ticks=10,horizon_seconds=3,coverage_end_ns=1_000_000_000 if kind=='coverage' else 3_000_000_000)
    assert r['label'][0]==3


def test_donor_is_earlier_other_place_and_ignores_future_targets():
    f=pd.DataFrame(dict(t_ns=np.arange(20,dtype=np.int64),source_ordinal=np.arange(20),
        approach_side=np.ones(20),zone_low_nano=np.arange(20)*100,origin_id=[str(i) for i in range(20)],
        position_relative=np.zeros(20),rms30=np.ones(20),clock_sin=np.zeros(20),clock_cos=np.ones(20)))
    for c in MEMORY:f['own_'+c]=np.arange(20)
    a=foreign_memory(f);b=foreign_memory(f.iloc[:12]);f['future_profit']=np.random.default_rng(0).normal(size=20)
    c=foreign_memory(f)
    assert a.loc[a.donor_known,'donor_ns'].lt(a.loc[a.donor_known,'t_ns']).all()
    assert a.loc[a.donor_known,'donor_price'].ne(a.loc[a.donor_known,'zone_low_nano']).all()
    assert a.donor_id.tolist()[:12]==b.donor_id.tolist()
    assert a.donor_id.tolist()==c.donor_id.tolist()


def test_null_dates_have_distinct_reproducible_streams():
    assert seed_for_day(7,'2026-08-24')==seed_for_day(7,'2026-08-24')
    assert seed_for_day(7,'2026-08-24')!=seed_for_day(7,'2026-08-25')
    assert seed_for_day(7,'2026-08-24')!=seed_for_day(8,'2026-08-24')
