"""Price identity and event-origin causality for the reused POI ledger."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from experiments.zone_episode_lab.episodes import (
    ECOLS, PCOLS, NS, build_episodes, quote_price_nano,
)


def quotes(times, bid, spread=.6):
    prices=np.rint(np.asarray(bid)*NS).astype(np.int64)
    return pd.DataFrame(dict(available_ns=np.asarray(times,dtype=np.int64)*NS,
        bid_nano=prices, ask_nano=prices+int(round(spread*NS)), valid=True,
        epoch=np.int64(1), source_ordinal=np.arange(len(prices),dtype=np.int64)))


def at_zone(frame):
    return frame.loc[frame.zone_low_nano.eq(100*NS)]


def test_default_mid_keeps_legacy_schema_and_values():
    q=quotes([0,1,2,6,7,11],[99.2,100.2,102.2,100.2,98.2,98.2])
    default=build_episodes(q)
    explicit=build_episodes(q,price_basis='mid')
    for a,b in zip(default,explicit):
        assert_frame_equal(a,b)
    events,episodes=default
    assert list(events.columns)==ECOLS+['event_type']
    assert list(episodes.columns[:len(PCOLS)])==PCOLS
    assert not any('price_nano' in c for c in events.columns)
    assert not any('price_nano' in c for c in episodes.columns)
    p=at_zone(episodes)
    assert list(p.arrival_mid_nano)==[int(100.5*NS),int(100.5*NS)]
    assert list(p.outcome)==['PASS_UP','PASS_DOWN']
    assert list(p.end_ns)==[5*NS,10*NS]


def test_bid_contact_differs_from_mid_and_does_not_depend_on_ask_distance():
    q=quotes([0,1,2,6],[99.8,100.2,102.2,102.2])
    bid_events,bid_episodes=build_episodes(q,price_basis='bid')
    mid_events,mid_episodes=build_episodes(q)
    b=at_zone(bid_episodes).iloc[0]
    m=at_zone(mid_episodes).iloc[0]
    assert b.arrival_ns==NS and b.arrival_price_nano==int(100.2*NS)
    assert b.entry_side==1 and b.outcome=='PASS_UP'
    assert m.arrival_ns==0 and m.entry_side==0 and m.outcome=='UNKNOWN_ENTRY'
    assert at_zone(bid_events).iloc[0].event_type=='ARRIVAL'
    assert at_zone(mid_events).iloc[0].event_type=='PRESENT_ON_RESTART'
    assert not any('mid_nano' in c for c in bid_events.columns)
    assert not any('mid_nano' in c for c in bid_episodes.columns)
    wider=q.copy(); wider['ask_nano']+=2*NS
    for a,b in zip((bid_events,bid_episodes),build_episodes(wider,price_basis='bid')):
        assert_frame_equal(a,b)
    assert np.array_equal(quote_price_nano(q,price_basis='bid'),q.bid_nano)


def test_retest_admission_uses_arrival_index_before_later_same_ns_publication():
    q=quotes([0,1,2,5,7,7,8,12],
             [99.8,100.2,102.2,102.2,100.8,102.2,98.8,98.8])
    events,episodes=build_episodes(q,price_basis='bid')
    current=at_zone(episodes).loc[lambda x:x.has_previous_departure].iloc[0]
    assert current.arrival_ns==7*NS
    assert current.arrival_index==4 and current.arrival_ordinal==4
    assert current.previous_departure_ns==5*NS
    # A clock-only snapshot sees the following publication, whose price differs.
    assert q.loc[q.available_ns.le(current.arrival_ns)].iloc[-1].bid_nano!=current.arrival_price_nano
    prefix=q.iloc[:int(current.arrival_index)+1].copy()
    p_events,p_episodes=build_episodes(prefix,price_basis='bid')
    before=((events.available_ns<current.arrival_ns) |
            ((events.available_ns==current.arrival_ns)&
             (events.source_ordinal<=current.arrival_ordinal)))
    assert_frame_equal(events.loc[before & events.event_type.ne('CENSORED')].reset_index(drop=True),
                       p_events.loc[p_events.event_type.ne('CENSORED')].reset_index(drop=True))
    p_current=at_zone(p_episodes).loc[lambda x:x.has_previous_departure].iloc[0]
    admission=['episode_id','zone_low_nano','zone_high_nano','epoch','arrival_ns',
        'arrival_index','arrival_ordinal','entry_side','arrival_price_nano',
        'previous_departure_ns','previous_departure_index','previous_departure_price_nano',
        'approach_path_nano','absence_seconds','approach_efficiency','absence_peak_distance_ticks']
    pd.testing.assert_series_equal(current[admission],p_current[admission],check_names=False)
    assert p_current.outcome=='CENSORED'  # terminal future is deliberately not a feature


def test_bid_restart_cannot_link_retest_across_missing_support():
    q=quotes([0,1,2,5,6,7,8],[99.8,100.2,102.2,102.2,102.2,100.2,100.2])
    q.loc[4,'valid']=False
    events,episodes=build_episodes(q,price_basis='bid')
    later=at_zone(episodes).loc[lambda x:x.arrival_ns.ge(7*NS)].iloc[0]
    assert later.entry_side==0 and not later.has_previous_departure
    assert at_zone(events).loc[lambda x:x.available_ns.eq(7*NS)].iloc[0].event_type=='PRESENT_ON_RESTART'


def test_symmetric_departure_explicitly_includes_lower_gate_equality():
    q=quotes([0,1,2,6],[101.2,100.2,99,99])
    _,legacy=build_episodes(q,price_basis='bid')
    _,symmetric=build_episodes(q,price_basis='bid',symmetric_departure=True)
    assert at_zone(legacy).iloc[0].outcome=='CENSORED'
    actual=at_zone(symmetric).iloc[0]
    assert actual.outcome=='PASS_DOWN' and actual.end_ns==5*NS
    assert actual.end_price_nano==99*NS
    with pytest.raises(ValueError,match='symmetric_departure'):
        build_episodes(q,symmetric_departure=1)


@pytest.mark.parametrize('basis',['ask','BID','',None])
def test_unknown_basis_is_rejected(basis):
    q=quotes([0,1],[100,101])
    with pytest.raises(ValueError,match='price_basis'):
        build_episodes(q,price_basis=basis)
    with pytest.raises(ValueError,match='price_basis'):
        quote_price_nano(q,price_basis=basis)
