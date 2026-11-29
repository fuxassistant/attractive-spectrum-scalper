import numpy as np
import pandas as pd

from experiments.poi_selfcrit_90.build import NS, first_outcome, friction_state, next_poi


def label(mid, seg=None, horizon=None, side=1):
    grid = np.arange(1, len(mid) + 1, dtype="int64") * NS
    return first_outcome(grid, np.asarray(mid), np.ones(len(mid)) if seg is None else seg,
                         0, (horizon or len(mid)) * NS, grid[-1], 1, side, 100., 100. + 3 * side)


def test_break_and_return_are_ordered_and_mirrored():
    path = np.r_[np.full(29, 103.), 100., np.full(30, 98.), np.full(30, 103.)]
    assert label(path)[:2] == ("RETURN", 60 * NS)
    assert label(200. - path, side=-1)[:2] == ("RETURN", 60 * NS)
    assert label(np.full(30, 102.5))[:2] == ("CONTINUE", 30 * NS)


def test_trigger_sealed_before_gap_and_deadline():
    prices = np.r_[np.full(30, 103.), 100.]
    groups = np.r_[np.ones(30), -1]
    assert label(prices, groups)[0] == "CONTINUE"
    groups[29] = -1
    assert label(prices, groups)[0] == "UNKNOWN"
    assert label(prices, horizon=29)[0] == "TIMEOUT"


def test_friction_requires_localization_and_compression():
    assert friction_state(.1, 1., 2., .5) == 1
    assert friction_state(.1, 1., 2., .25) == 0
    assert np.isnan(friction_state(np.nan, 1., 2., .5))


def test_next_zone_only_uses_published_coarse_centres():
    z = pd.DataFrame(dict(t=[1, 2, 3, 4], center=[102., 104., 103., 102.], sc=[100, 200, 500, 200]))
    assert next_poi(z, 2, 1, 100., 100.5) == 104.
    assert next_poi(z, 3, 1, 100., 100.5) == 103.
