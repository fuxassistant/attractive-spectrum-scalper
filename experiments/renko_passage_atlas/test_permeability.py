import numpy as np
import pandas as pd
import pytest

from experiments.renko_passage_atlas.permeability import NS, STATUS, snapshots, trace


@pytest.mark.parametrize(("side","relative","seconds","expected"), [
    (1, [-1,0,2], [0,2,3], "pass"),
    (-1, [-1,0,-2], [0,2,3], "reject"),
    (1, [-1,3], [0,2], "jump_through"),
    (-1, [-1,-1], [0,900], "no_contact"),
    (1, [-1,-1], [0,899], "unknown_before"),
    (-1, [-1,0,0], [0,2,302], "timeout"),
    (1, [-1,0,0], [0,2,301], "unknown_after"),
    (1, [0,1], [0,2], "already_crossed"),
])
def test_supported_clock_and_first_passage(side, relative, seconds, expected):
    t = np.array(seconds, dtype="int64") * NS
    mid = 2 * (100 + np.array(relative, dtype="int64") * side) * NS
    _, _, code = trace(t, mid, 0, 100 * NS, side)
    assert STATUS[code] == expected


def test_level_coordinates_hidden_until_confirmation():
    days = ["2026-08-27", "2026-08-28", "2026-08-28", "2026-08-28"]
    events = pd.DataFrame(dict(date=days, symbol=["GC"]*4, scale=[1,2,5,10],
                               level=[104.,102.,101.,110.], available_ns=[1,3,9,11]))
    origins = pd.DataFrame(dict(date=[days[-1]]*2, symbol=["GC"]*2,
                                signal_ns=[7,9], mid=[100.,100.], origin_id=[0,1]))
    levels = snapshots(origins, events)
    above = levels[(levels.surface=="actual") & (levels.direction==1)].sort_values("origin_id")
    assert above.level_nano.tolist() == [102*NS, 101*NS]
    assert above.n_scales.tolist() == [1, 2]
