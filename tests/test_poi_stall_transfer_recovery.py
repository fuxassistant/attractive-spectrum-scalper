import numpy as np
import pytest

from experiments.poi_exit_reentry.replay import Tape
from experiments.poi_stall_transfer.recovery import NS, close_branch


def tape(ms, bid, groups):
    b=np.array(bid,dtype="int64")*NS
    return Tape(np.array(ms,dtype="int64")*1_000_000,b,b+NS,
                np.ones(len(b),dtype="int64"),np.ones(len(b),dtype="int64"),
                np.array(groups,dtype="int32"))


def test_close_timeout_waits_for_emergency_latency_and_uses_new_ask():
    book=tape([0,1050,1120],[100,101,103],[1,1,1])
    out=close_branch(book,0,-1,20*NS,5*NS,0)
    assert out["fault_ns"]==NS and out["exit_ns"]==1120_000_000
    assert out["exit_nano"]==104*NS and out["forced"] and out["fault"]=="order_wait_1s"


@pytest.mark.parametrize("ms,bids,groups,reason,fault,fill",[
    ([0,20,60,120],[100,0,110,102],[1,-1,2,2],"invalid_or_reset",20,120),
    ([0,20,20000],[100,100,110],[1,1,2],"silence_15s",15020,20000),
    ([0,5,60,150],[100,0,108,107],[1,-1,2,2],"invalid_or_reset",5,150)])
def test_observed_data_fault_drives_next_valid_sale(ms,bids,groups,reason,fault,fill):
    out=close_branch(tape(ms,bids,groups),0,1,20*NS,30*NS,None)
    assert (out["fault"],out["fault_ns"],out["exit_ns"])==(reason,fault*1_000_000,fill*1_000_000)
    assert out["exit_nano"]==bids[-1]*NS and out["exit_qty"]==1


def test_ordinary_protection_preserved_and_session_end_cannot_supply_fictitious_fill():
    book=tape([0,100,220],[100,98,97],[1,1,1])
    out=close_branch(book,0,1,NS,10*NS,None)
    assert out["order"]=="stop" and not out["forced"] and out["exit_nano"]==97*NS
    book=tape([0,50,500],[100,0,99],[1,-1,2])
    assert close_branch(book,0,1,NS,500_000_000,None)["exit_ns"]==-1


def test_break_after_stop_trigger_beats_outstanding_market_order():
    book=tape([0,20,40,125,165],[100,98,0,99,93],[1,1,-1,2,2])
    out=close_branch(book,0,1,NS,10*NS,None)
    assert out["order"]=="stop" and out["trigger_ns"]==20_000_000
    assert out["fault_ns"]==40_000_000 and out["fault_order_due_ns"]==140_000_000
    assert out["exit_ns"]==165_000_000 and out["exit_nano"]==93*NS
