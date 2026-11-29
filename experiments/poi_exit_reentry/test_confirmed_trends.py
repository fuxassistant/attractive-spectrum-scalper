import numpy as np

from experiments.poi_exit_reentry.confirmed_trends import first_confirmation, aligned_after_entry


def test_dwell_and_peak_must_belong_to_same_alignment_run():
    times = np.array([0,10,18,50,70,90,152,155])
    pnl = np.array([2.,4.1,3.,3.,3.,2.,2.1,2.])
    aligned = np.array([1,1,0,1,1,1,1,1],bool)
    assert first_confirmation(times,pnl,aligned,2.,4.,60)==-1
    pnl[-2] = 4.
    assert first_confirmation(times,pnl,aligned,2.,4.,60)==152


def test_chunk_end_can_confirm_dwell_even_without_new_publication():
    t = np.array([1,7,21,69])
    assert first_confirmation(t,np.array([2.,2.,4.,1.]),np.ones(4,bool),2.,4.,60)==61


def test_an_old_brick_or_a_tie_at_entry_is_ineligible():
    t = np.array([100,105,110,120,130])
    assert aligned_after_entry(t,(np.array([90,100,110,130]),np.array([1,1,1,-1])),100,1).tolist()==[
        False,False,True,True,False]
