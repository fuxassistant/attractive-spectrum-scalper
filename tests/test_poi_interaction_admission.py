"""Independent admission checks using real BID episode construction."""
import numpy as np
import pandas as pd
import pytest

from experiments.poi_interaction_v1.prepare import admit_contacts
from experiments.zone_episode_lab.episodes import NS, build_episodes


DATE='2026-08-24'
BASE=int(pd.Timestamp(DATE+'T07:00:00Z').value)
CFG=dict(bin_ticks=10,departure_ticks=10,confirmation_seconds=3,
         max_quote_age_seconds=30,symmetric_departure=True)


def tape(seconds, bids):
    bid=np.rint(np.asarray(bids)*NS).astype(np.int64)
    return pd.DataFrame(dict(available_ns=BASE+np.asarray(seconds,dtype=np.int64)*NS,
        bid_nano=bid,ask_nano=bid+200_000_000,valid=True,epoch=np.int64(4),
        source_ordinal=np.arange(len(bid),dtype=np.int64)+100))


def standard():
    return tape([0,1,2,5,6,7,8,12],
                [99.8,100.2,102.2,102.2,101.5,100.8,98.8,98.8])


def ledger(q):
    return build_episodes(q,price_basis='bid',**CFG)


def admit(q, *, selection_ns=BASE, saved=None):
    events,episodes=ledger(q) if saved is None else saved
    return admit_contacts(q,events,episodes,date=DATE,selection_ns=selection_ns,config=CFG)


def row(frame, second, low=100):
    part=frame.loc[frame.zone_low_nano.eq(low*NS)&frame.t_ns.eq(BASE+second*NS)]
    assert len(part)==1
    return part.iloc[0]


def test_known_prior_visit_and_first_separated_retest_are_admitted():
    q=standard();audit,observations=admit(q)
    first=row(audit,1);assert not first.admitted
    assert first.reason=='NO_COMPLETED_KNOWN_PRIOR_VISIT'
    current=row(observations,7)
    assert current.origin_index==5 and current.source_ordinal==105
    assert current.approach_side==1  # price approaches from above
    assert current.origin_bid_nano==int(100.8*NS)
    assert current.previous_departure_ns==BASE+5*NS
    assert current.approach_start_ns==BASE+6*NS
    assert current.poi_available_ns==BASE+NS
    assert current.prior_visits==1 and current.absence_seconds==2
    assert current.previous_dwell_seconds==1
    assert current.previous_duration_seconds==4


def test_tiny_edge_wiggles_do_not_create_new_retest_opportunities():
    q=tape([0,1,2,3,4,8],[99.8,100.2,101.4,100.8,101.6,100.2])
    events,episodes=ledger(q)
    zone=events.loc[events.zone_low_nano.eq(100*NS)]
    assert zone.event_type.eq('EDGE_RETURN').sum()==2
    assert zone.event_type.eq('ARRIVAL').sum()==1
    assert not zone.event_type.eq('DEPARTURE_CONFIRMED').any()
    audit,observations=admit(q,saved=(events,episodes))
    assert audit.loc[audit.zone_low_nano.eq(100*NS)].admitted.sum()==0
    assert observations.empty


def test_same_ns_origin_uses_source_ordinal_and_matches_exact_prefix():
    q=tape([0,1,2,5,6,7,7,8,12],
           [99.8,100.2,102.2,102.2,101.5,100.8,102.2,98.8,98.8])
    _,observations=admit(q)
    actual=row(observations,7)
    assert actual.origin_index==5 and actual.source_ordinal==105
    assert q.loc[q.available_ns.eq(actual.t_ns)].iloc[-1].bid_nano!=actual.origin_bid_nano
    _,prefix_observations=admit(q.iloc[:int(actual.origin_index)+1].copy())
    pd.testing.assert_series_equal(actual,row(prefix_observations,7),check_names=False)


@pytest.mark.parametrize('selection_offset',[6*NS,6*NS+NS//2])
def test_poi_must_be_available_strictly_before_approach(selection_offset):
    audit,observations=admit(standard(),selection_ns=BASE+selection_offset)
    actual=row(audit,7)
    assert not actual.admitted
    assert actual.reason=='POI_NOT_AVAILABLE_BEFORE_APPROACH'
    assert observations.empty


def test_lower_far_equality_is_not_mistaken_for_approach():
    q=tape([0,1,2,5,6,7,8,12],[101.2,100.2,99,99,99.5,100.2,102.2,102.2])
    _,observations=admit(q)
    actual=row(observations,7)
    assert actual.approach_side==-1
    assert actual.previous_departure_ns==BASE+5*NS
    assert actual.previous_departure_price_nano==99*NS
    assert actual.approach_start_ns==BASE+6*NS


def test_exact_30_second_gap_resets_admission_and_place_memory_identity():
    q=tape([0,1,2,5,6,7,8,12,42,43,44,47,48,49,50,54],
           [99.8,100.2,102.2,102.2,101.5,100.8,98.8,98.8,
            98.8,100.2,102.2,102.2,101.5,100.8,98.8,98.8])
    audit,observations=admit(q)
    old=row(observations,7)
    broken=row(audit,43)
    assert not broken.admitted and broken.reason=='PRIOR_SUPPORT_BREAK'
    fresh=row(observations,49)
    assert old.epoch==fresh.epoch
    assert old.support_segment_id!=fresh.support_segment_id
    assert old.poi_id!=fresh.poi_id
    assert fresh.poi_available_ns==BASE+43*NS
    assert fresh.prior_visits==1


def test_future_price_poison_and_current_completion_fields_cannot_change_x():
    q=standard();events,episodes=ledger(q)
    _,observations=admit(q,saved=(events,episodes))
    expected=row(observations,7)
    poisoned=q.copy()
    poisoned.loc[6:,'bid_nano']=np.array([105,150],dtype=np.int64)*NS
    poisoned['ask_nano']=poisoned.bid_nano+200_000_000
    _,changed=admit(poisoned)
    pd.testing.assert_series_equal(expected,row(changed,7),check_names=False)
    mutated=episodes.copy()
    current=mutated.episode_id.eq(expected.episode_id)
    assert current.sum()==1
    # All changed fields describe the not-yet-known termination of this visit.
    mutated.loc[current,'end_ns']=BASE+500*NS
    mutated.loc[current,'outcome_code']=3
    mutated.loc[current,'outcome']='REJECT_UP'
    mutated.loc[current,'end_price_nano']=999*NS
    mutated.loc[current,'core_dwell_ns']=499*NS
    mutated.loc[current,'core_dwell_seconds']=499.
    mutated.loc[current,'duration_seconds']=493.
    mutated.loc[current,'path_nano']=12345*NS
    _,altered=admit(q,saved=(events,mutated))
    pd.testing.assert_series_equal(expected,row(altered,7),check_names=False)


def test_route_selection_after_contact_rejects_origin_before_other_checks():
    audit,observations=admit(standard(),selection_ns=BASE+8*NS)
    assert row(audit,7).reason=='OUTSIDE_DECISION_CLOCK'
    assert observations.empty
