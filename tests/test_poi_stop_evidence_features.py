"""Native public-clock features anchored at the actual stop fill."""
import numpy as np
import pyarrow as pa
import pytest

from experiments.poi_stop_evidence.features import consolidated, measure


NS = 10**9


def quotes():
    time = np.array([0, 1, 2, 3, 4, 5, 6])*NS
    bid = np.array([85, 98, 97, 101, 101, 102, 120])*NS
    ask = bid + 2*NS
    return time, bid, ask, np.ones(7, dtype=bool), np.ones(7, dtype=int)


def test_native_prefix_has_no_pre_stop_or_future_movement():
    arrays = quotes()
    stop, decision = NS, 5*NS+NS//2
    result = measure(*arrays, stop, decision, 100., 1, 2.)
    cropped = tuple(a[1:6] for a in arrays)
    assert measure(*cropped, stop, decision, 100., 1, 2.) == result
    assert result['post_publications'] == 4
    assert result['post_price_changes'] == 3
    assert result['post_move_r'] == 2.
    assert result['post_path_r'] == 3.
    assert result['post_adverse_r'] == .5
    assert result['post_recovery_r'] == 2.5
    assert result['post_inside_fraction'] == pytest.approx(2.5 / 4.5)
    assert result['post_wall_crossings'] == 1
    assert result['post_longest_flat_fraction'] == pytest.approx(2/4.5)
    assert result['post_max_gap_s'] == 1.
    assert result['post_quote_age_s'] == .5


def test_short_mirror_preserves_oriented_position_and_recovery():
    t,b,a,valid,epoch = quotes()
    args = (NS, 5*NS, 100.)
    long = measure(t,b,a,valid,epoch,*args,1,2.)
    short = measure(t,200*NS-a,200*NS-b,valid,epoch,*args,-1,2.)
    assert long.pop('stop_px') == 98.
    assert short.pop('stop_px') == 102.
    assert long == short


def test_static_quote_carries_to_decision_includes_start_and_excludes_left_history():
    arrays = quotes()
    result = measure(*arrays, NS, NS+NS//2, 99., 1, 1.)
    assert (result['post_publications'], result['post_longest_flat_fraction']) == (0, 1.)
    assert (result['post_inside_fraction'],result['post_quote_age_s']) == (1.,.5)
    assert result['post_path_r'] == 0.


def test_same_time_publication_final_price_requires_all_rows_and_one_epoch():
    raw = pa.table(dict(available_ns=[1,1,2,2,3,3,4],bid_nano=[5,7,8,8,8,8,5],
                        ask_nano=[8,9,9,9,9,9,8],valid=[True,True,False,True,True,True,True],
                        epoch=[1,1,1,1,2,3,3]))
    time, bid, ask, valid, epoch = consolidated(raw)
    assert time.tolist() == [1,2,3,4]
    assert bid.tolist() == [7,8,8,5] and ask.tolist() == [9,9,9,8]
    assert valid.tolist() == [True,False,False,True]
    assert epoch.tolist() == [1,1,3,3]


@pytest.mark.parametrize('condition', ['absent_fill','invalid','break','stale','zero_elapsed'])
def test_missing_support_is_unknown(condition):
    t,b,a,valid,epoch = quotes()
    start, end = NS, 4*NS
    if condition == 'absent_fill':
        start += 200
    if condition == 'invalid':
        valid[2] = False
    if condition == 'break':
        epoch[3:] += 1
    if condition == 'stale':
        end = t[-1]+16*NS
    if condition == 'zero_elapsed':
        end = start
    assert measure(t,b,a,valid,epoch,start,end,100.,1,1.) is None
