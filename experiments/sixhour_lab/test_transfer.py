import numpy as np
import pandas as pd
from .legacy_gc import transfer_day
from .legacy_actor_gc import native
from .legacy_native_margin import summarize_daily


def test_paired_counts_and_cash_agree_on_calendar_date_index():
    d=pd.DataFrame(dict(day=["2026-06-01","2026-06-02"]*2,
                        arm=["no_margin"]*2+["fixed_0225"]*2,
                        net=[5.,np.nan,7.,-3.],quoted=[5.,2.,7.,-3.],orders=[2,3,2,1]))
    result=summarize_daily(d)
    row=result.query("split=='test' and arm=='fixed_0225' and support=='same_strict_days'").iloc[0]
    assert row.known==row.paired_known_days==1
    assert row.orders==2 and row.settled==7 and row.paired_gain==2


def test_shared_commands_use_bid_ask_once_and_verify_reversal_depth():
    s=pd.DataFrame(dict(intended_position=[1,-1,0],position=[1,-1,0],previous_position=[0,1,-1],
        dec_seg=[1,1,1],fill_seg=[1,1,1],fill_bid=[100.,103.,99.],fill_ask=[100.4,103.4,99.4],
        fill_bsize=[2,1,2],fill_asize=[2,2,2],fill_price=[100.2,103.2,99.2],net_delta=[0,0,6.2]))
    out=transfer_day(s,.20)
    assert np.isclose(out["net"],6.2)
    assert np.isclose(out["spot_matched"],6.2)
    assert out["turnover"]==4 and out["insufficient_touch_qty"]==1 and np.isnan(out["strict"])


def test_native_actor_scores_with_marked_account_and_closes_at_session_end():
    e=np.zeros((2,64),dtype=np.float32)
    b=np.array([100.,102.]);a=b+.4;sg=np.ones(2,dtype=np.int64);sz=2*sg
    z=native(e,b,a,b,a,sg,sg,sz,sz,np.array([True,False]),np.array([1,0]),
        np.zeros((64,68)),np.zeros(64),np.zeros((3,64)),np.array([0.,0.,1.]),10000.,10000.,100.,2.)
    assert np.isclose(z[0],1.6) and z[1:3]==(1,2)
    assert z[-1].tolist()==[1,0]


def test_reversal_pays_both_real_levels_and_can_require_flat_first():
    e=np.zeros((3,64));e[:,0]=[1,-1,0]
    w1=np.zeros((64,68));w1[0,0]=1;w1[1,0]=-1
    w2=np.zeros((3,64));w2[0,1]=2;w2[2,0]=2
    bid=np.array([100.,102.,101.]);ask=bid+.4
    ones=np.ones(3,dtype=np.int64)
    base=(e,bid,ask,bid,ask,ones,ones,ones,ones,np.ones(3,dtype=np.bool_),np.array([1,1,0]),
          w1,np.zeros(64),w2,np.array([0.,.1,0.]),10000.,10000.,100.,2.,0.,0.,False)
    depth=native(*base,bid-.1,ask+.1,False)
    assert np.isclose(depth[0],2.) and depth[2]==4 and depth[4]==0
    assert depth[-1].tolist()==[1,-1,0]
    simple=native(*base,None,None,True)
    assert np.isclose(simple[0],1.6) and simple[2]==2 and simple[4]==0
    missing_bid=np.array([99.9,np.nan,100.9])
    unknown=native(*base,missing_bid,ask+.1,False)
    assert np.isnan(unknown[0]) and unknown[4]==1
