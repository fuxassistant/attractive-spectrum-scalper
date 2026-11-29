import numpy as np
import pandas as pd

from experiments.poi_contact_decision.entry_plan import DAY_NS, lookup
from experiments.poi_contact_decision.latency import quote_at_delayed_close


def test_observations_maturing_on_training_cut_cannot_change_selected_plan():
    cutoff = 60*DAY_NS
    session = np.arange(96)//8
    history = pd.DataFrame(dict(date=session, scale=2, spread_band=0, duration_band=1,
                                signal_ns=(10+session)*DAY_NS, mature_ns=(10+session)*DAY_NS+900_100_000_000,
                                hold_cash=-1.0, poi_cash=2.0))
    poisons = history.assign(mature_ns=cutoff, hold_cash=1000., poi_cash=-1000.)
    combined = pd.concat([history, poisons], ignore_index=True)
    result = lookup(combined, cutoff)
    assert result.iloc[0].plan == -1 and result.iloc[0].n == 96
    assert result.iloc[0].last_mature < cutoff
    assert lookup(history.loc[history.date.ne(0)],cutoff).empty


def test_slower_manual_order_loses_to_protection_but_earlier_fill_remains_observable():
    ms = 1_000_000
    clock = np.array([0,20,100,150,180,220],dtype=np.int64)*ms
    bid = np.array([100,101,100,96,94,93],dtype=np.int64)*10**9
    ask = bid+10**9
    rows = pd.DataFrame(dict(origin_id=[7,8],entry_ns=[0,0],side=[1,-1],decision_ns=[20*ms]*2,
                             hold_trigger_ns=[80*ms,-1]))
    before = quote_at_delayed_close(clock,bid,ask,rows,100)
    after = quote_at_delayed_close(clock,bid,ask,rows,250)
    assert before.fill_ns.tolist()==[120*ms,120*ms]
    assert before.cash.tolist()==[-1.,-1.]
    assert after.fill_ns.tolist()==[180*ms,-1]
    assert after.cash.iloc[0]==-7. and np.isnan(after.cash.iloc[1])
    assert after.protected_first.tolist()==[True,False]
