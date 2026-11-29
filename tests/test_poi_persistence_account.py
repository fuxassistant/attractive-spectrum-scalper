import numpy as np
import pandas as pd

from experiments.poi_persistence.evaluate import closed_drawdown, consecutive_losses, choose_at_signal


def test_closed_drawdown_includes_starting_capital():
    assert closed_drawdown([-2., 3., -1., -4.]) == 5.
    assert consecutive_losses([-2., 3., -1., -4., 0.]) == 2


def test_wait_releases_slot_when_the_signal_is_public_and_preserves_first_loss():
    idx = ["a","b"]
    common = dict(episode_id=idx, signal=["reclaim","acceptance"],decision_ns=[13,14],
                  exit_ns=[18,19], pnl=[3.,np.nan],incremental_pnl=[4.,np.nan],
                  min_mark=[-2.,np.nan],qty=[1,1],entry_ns=[14,15],entry_px=[100.,99.],
                  action_side=[1,1],exit_px=[102.,np.nan],action=["retry","unknown"],
                  reason=["target","missing"],rule=["signal_same_1"]*2)
    same=pd.DataFrame(common)
    flip=same.assign(rule="signal_flip_1", pnl=[-2.,np.nan], action="flip")
    initial=same.assign(pnl=[-1.,-1.],min_mark=[-1.25,-2.],exit_ns=[10,11])
    # A lost exit quote on the unchosen retry must not contaminate a known WAIT.
    chosen=choose_at_signal(same,flip,initial,np.array([1,0]),"probe")
    assert chosen.pnl.tolist()==[3.,-1.]
    assert chosen.exit_ns.tolist()==[18,14]
    assert chosen.min_mark.tolist()==[-2.,-2.]
    assert chosen.qty.tolist()==[1,0]
