import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.clock_admission import clocks, day_accounts, matrices


def fixture(times):
    dates=pd.to_datetime(times,utc=True)
    return pd.DataFrame(dict(decision_ns=dates.as_unit('ns').asi8,date=dates.strftime('%Y-%m-%d')))


def test_local_auction_and_overlapping_release_wall_clock_in_autumn():
    x=fixture(['2025-10-22 14:00','2025-10-29 14:00','2025-10-29 15:00','2025-11-05 15:00','2025-10-29 18:00'])
    c,d=clocks(x)
    assert c.dst_mismatch.tolist()==[False,True,True,False,True]
    assert c.lbma_pm_after.tolist()==[True,False,True,True,False]
    assert d['us_1000'][1].tolist()==[True,True,False,True,False]
    assert c.fomc_after.tolist()==[False,False,False,False,True]
    assert not any(k.startswith('us_1000') for k in c)


def test_calendar_venue_local_holidays_and_earlier_shift():
    x=fixture(['2025-10-02 02:15','2026-02-16 02:15','2026-02-24 02:15',
               '2025-12-24 10:30','2025-12-24 15:00','2025-12-24 10:00'])
    c,_=clocks(x)
    assert c.sge_am_after.tolist()[:3]==[False,False,True]
    assert c.lbma_am_after.tolist()[3:] == [True,False,False]
    assert not c.lbma_pm_after.iloc[4]
    assert clocks(x,-30)[0].lbma_am_after.iloc[-1]


def test_wait_cash_nonfill_zero_unknown_intersection_and_equal_minute_control():
    x=fixture(['2026-01-05 12:15','2026-01-06 12:15','2026-01-07 12:15','2026-01-08 12:15'])
    x=x.assign(origin_id=np.arange(4),eligible=True,position_frac=.3,width=1.)
    y=pd.DataFrame(dict(origin_id=np.arange(4),outcome=[2.,0.,np.nan,-1.],status=[1,0,2,1],risk_unit=.5,
                        strict_ok=pd.array([True,False,None,False],dtype='boolean'),
                        favorable_ok=pd.array([True,False,None,False],dtype='boolean'),entry_offset_ns=[2,-1,-1,2]))
    p=x[['origin_id']].copy()
    for prefix in ['send_','rank_']:
        for role in ['time','state','time_state','venue_only','interaction','additive','shift_+30','shift_-30','shift_+60','shift_-60']:
            p[prefix+role]=[True,True,False,False]
    p['send_wait']=False
    p['send_mechanical']=True
    a,z=day_accounts(x,y,p)
    a=pd.DataFrame(a).groupby('role').sum(numeric_only=True)
    assert a.loc['send_interaction','observed_net']==2 and a.loc['send_mechanical','observed_net']==1
    assert a.loc['send_interaction','known_grid']==4 and a.loc['send_mechanical','known_grid']==3
    assert np.isclose(a.loc['send_matched_exact_utc','sent_equiv'],2)
    assert np.isclose(a.loc['send_matched_exact_utc','observed_net'],2/3)
    assert a.loc['send_wait','known_grid']==4 and a.loc['send_interaction','nonfill_equiv']==1


def test_x_cannot_use_outcomes_and_does_not_depend_on_later_rows():
    x=fixture(['2025-10-17 10:15','2025-10-17 12:15'])
    for k in ['width','spread','position_frac','iterations','center_crossings','center_shift_frac','width_change_frac',
              'outside_fraction','path_efficiency','low_edge_fraction','high_edge_fraction']:
        x[k]=[.4,.6]
    a=matrices(x.iloc[:1],0)
    b=matrices(x.assign(net=[-1e8,1e8],entry_price=1e9,activated=True),0)
    for key in a:
        np.testing.assert_array_equal(a[key][0],b[key][0])
