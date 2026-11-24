import json

import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_player_v1.events import BAR_COLUMNS, FEATURES, RAW_COLUMNS, build_test, make_year, schedule
from experiments.amplitude_player_v1.external_events import make_external_window


def source(birth=1_000_000,prices=None):
    ids=np.arange(birth-48,birth+121);close=np.full(len(ids),100.50)
    close[:48]=np.tile([100.,101.],24);close[47]=100.50
    if prices is not None:close[48:48+len(prices)]=prices
    return pd.DataFrame(dict(minute=ids,open=close,high=close+.01,low=close-.01,close=close,tick_volume=6))


def test_first_visit_dwell_recovery_and_completed_cycle_both_sides():
    t=1_000_000;b=source(t,[100.10,100.12,100.27,100.55,100.92,100.70,100.45,100.11]);_,ep,x,o=make_year(b,[t])
    assert ep.birth_status.tolist()==[0] and o.end_reason.tolist()==[0]
    assert x.iloc[:3].kind_code.tolist()==[0,1,2] and list(x.iloc[:3].side)==[1,1,1]
    short=x.query('side<0 and kind_code==0').iloc[0];assert short.own_visits==1 and short.opposite_visits==1
    second=x[x.decision_minute==t+8].iloc[0]
    assert second.own_roundtrips==1 and second.own_visits==2 and second.opposite_visits==1
    assert second.own_literal_roundtrips==0 and second.stop_price==pytest.approx(99.9)
    assert second.target_price==pytest.approx(100.5) and second.room_after_cost==pytest.approx(.39-.5)
    assert (x.fill_minute==x.decision_minute).all() and (x.decision_minute+9<=x.deadline_minute).all()
    assert not {'end_minute','end_reason','net','fill_price','event_id','episode_id'}.intersection(FEATURES)


def test_all_features_prefix_invariant_even_when_next_open_is_absent():
    t=1_000_000;b=source(t,[100.10,100.12,100.27,100.55,100.92]);_,_,x,_=make_year(b,[t]);cut=t+3
    missing=b[b.minute<cut];_,ep,known,o=make_year(missing,[t])
    pd.testing.assert_frame_equal(known,x[x.decision_minute<=cut].reset_index(drop=True))
    assert ep.birth_status.iloc[0]==0
    assert o.iloc[0].to_dict()=={'episode_id':t,'end_minute':cut,'end_reason':3,'first_unobserved_minute':cut,'available_minute':cut+1}


def test_break_known_after_its_close_and_late_opportunities_do_not_enter():
    t=1_000_000;b=source(t,[100.11,99.25,99.24,100.12]);_,_,x,o=make_year(b,[t])
    assert x.decision_minute.tolist()==[t+1] and o.end_minute.iat[0]==t+3 and o.end_reason.iat[0]==1
    c=source(t);c.loc[c.minute==t+115,['open','high','low','close']]=[100.1,100.11,100.09,100.1]
    _,_,x,o=make_year(c,[t]);assert x.empty and o.end_minute.iat[0]==t+120


def test_calendar_keeps_a_completely_absent_test_weekday(tmp_path):
    # Entirely synthetic file, including the declared dates. No external data is opened.
    day='2091-04-05';empty_day='2091-04-06'
    # Use actual Mon/Tue weekday labels regardless of calendar century.
    days=pd.date_range('2091-04-01',periods=8,freq='D',tz='UTC');work=days[days.weekday<5];day,empty_day=[d.date().isoformat() for d in work[:2]]
    start=schedule([day])[0];s=source(start)
    raw=s.assign(timestamp_ms=s.minute*60000,timestamp_utc=pd.to_datetime(s.minute,unit='m',utc=True).dt.strftime('%Y-%m-%dT%H:%M:00+00:00'))
    file=tmp_path/'fake.csv';raw[['timestamp_utc',*RAW_COLUMNS]].to_csv(file,index=False)
    dates=tmp_path/'dates.json';dates.write_text(json.dumps({'primary':[day],'extended':[day,empty_day],'extension_only':[empty_day]}))
    freeze=tmp_path/'freeze.json';freeze.write_text('{"status":"FROZEN_BEFORE_TEST"}');out=tmp_path/'checked'
    build_test(file,'unused',out,freeze,dates)
    year=str(pd.Timestamp(day).year);ep=pd.read_parquet(out/year/'episodes.parquet');s2=schedule([empty_day]);missing=ep[ep.episode_id.isin(s2)]
    assert len(missing)==10 and (missing.birth_status==1).all() and len(ep)==20
    assert not pd.read_parquet(out/year/'events.parquet').episode_id.isin(s2).any()


def test_external_window_removes_only_partial_boundaries_and_preserves_internal_gaps():
    day='2091-05-08';day=pd.bdate_range(day,periods=1)[0];grid=schedule([day]);birth=grid[3]
    t=np.arange(birth-48,birth+120+120);b=pd.DataFrame(dict(minute=t,open=100.,high=100.1,low=99.9,close=100.,tick_volume=1));b=b[~b.minute.between(birth+95,birth+118)]
    _,origin,_,_=make_external_window(b,[birth,birth+120]);assert origin.episode_id.tolist()==[birth,birth+120]
    with pytest.raises(ValueError,match='omit'):make_external_window(b,[birth])


def test_explicit_empty_grid_has_origin_rows_and_no_fake_prices():
    t=1_000_000;bars,org,events,obs=make_year(pd.DataFrame(columns=BAR_COLUMNS),[t])
    assert bars.empty and events.empty and org.birth_status.iat[0]==1 and obs.end_reason.iat[0]==-1
