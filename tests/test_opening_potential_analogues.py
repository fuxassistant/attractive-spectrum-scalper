"""Whole-origin retrieval semantics and shared-weight coherence checks."""
import numpy as np
import pandas as pd
import pytest

from experiments.opening_potential_v1.analogues import (
    GEOMETRY, NS, VARIANTS, WholePathMemory, feature_vector, mixture_coherence, whole_origins,
)

BASE=int(pd.Timestamp("2026-07-20",tz="UTC").value)


def outcomes(up=True):
    y=np.zeros((4,14))
    # A monotone +/-2R path: first passage mirrors, clean actions retain actual
    # outcomes. Every head derives from this same possible price path.
    for a in range(4):
        positive=(a<2)==up
        y[a,0 if positive else 3]=1
        y[a,9 if positive else 7]=1  # retained +1R, or NO_GAIN1
        y[a,12]=float(a%2+1) if positive else -1.
        y[a,13]=y[a,12]-.3
    return y.ravel()


def row(i,phase="DRIVE",*,split="train",date="2026-07-20",t_ns=None,release_ns=None):
    t=BASE+(i+1)*NS if t_ns is None else t_ns
    r=dict(origin_id=f"{date}:{phase}:{i}",episode_id=f"{date}:episode:{i}",date=date,
        phase=phase,symbol="GCQ6",split=split,excluded_main=False,t_ns=t,
        release_ns=t+300*NS if release_ns is None else release_ns,outcomes=outcomes(i%2==0))
    r.update({c:0. for c in GEOMETRY})
    r.update(x_place_profile_two_dwell_fraction=.01,x_place_profile_two_current_dwell_share=.5,
        x_place_order_two_completed=4.,x_place_order_two_pass_with=2.,x_place_order_two_reject_against=2.,
        x_place_order_two_last_duration_change_s=0.,x_place_order_ongoing=1.,x_place_order_ongoing_duration_s=30.)
    return r


def machine():
    bank=pd.DataFrame([row(i,p) for p in ("DRIVE","COUNTER") for i in range(70)])
    metadata={"2026-07-20":dict(symbol="GCQ6",excluded_main=False),
              "2026-07-21":dict(symbol="GCQ6",excluded_main=False)}
    return WholePathMemory(bank,metadata=metadata,training_cutoff_ns=BASE+86400*NS)


def query():
    return row(500,split="test",date="2026-07-21",t_ns=BASE+90000*NS)


def test_single_neighbor_weights_mix_all_actions_and_heads():
    memory=machine();q=query()
    for variant in VARIANTS:
        a=memory.assess(q,variant=variant)
        assert len(a["neighbors"]["neighbor_weights"])==64
        assert sum(a["neighbors"]["neighbor_weights"])+a["neighbors"]["prior_weight"]==pytest.approx(1)
        result=mixture_coherence(a["path"][None],a["retention"][None],a["q_clean"][None])
        assert result["violations"]==0


def test_current_target_poison_does_not_enter_query_distance_or_prediction():
    memory=machine();q=query();a=memory.assess(q)
    poisoned={**q,"outcomes":np.arange(56)+99,"economic_reward_R":1e20,"full_horizon_known":False}
    b=memory.assess(poisoned)
    assert np.array_equal(a["whole_vector"],b["whole_vector"])
    assert a["neighbors"]==b["neighbors"]


def test_recent_bank_requires_strict_maturity_and_distinct_episode():
    memory=machine();q=query();t=q["t_ns"]
    recent=pd.DataFrame([row(i,split="validation",date="2026-07-21",t_ns=t-1000*NS,
                              release_ns=t-1) for i in range(32)])
    recent.loc[0,"episode_id"]=q["episode_id"]
    recent.loc[1,"release_ns"]=t
    a=memory.assess(q,recent,"analogue_hot")
    assert a["neighbors"]["recent_pool_count"]==30
    assert a["neighbors"]["hot_used"]
    assert a["neighbors"]["recent_ess"]==pytest.approx(30)
    assert a["neighbors"]["prior_weight"]==pytest.approx(.125)
    assert not set(recent.origin_id.iloc[:2]) & set(a["neighbors"]["neighbor_origin_ids"])
    b=recent.copy();b.at[1,"outcomes"]=np.arange(56)+100
    assert np.array_equal(a["whole_vector"],memory.assess(q,b,"analogue_hot")["whole_vector"])


@pytest.mark.parametrize("defect",["contract","old_day","excluded_previous","too_few","wrong_phase"])
def test_hot_fallback_when_local_support_not_admitted(defect):
    memory=machine();q=query();t=q["t_ns"]
    r=pd.DataFrame([row(i,split="validation",date="2026-07-20",t_ns=t-1000*NS,release_ns=t-1) for i in range(32)])
    if defect=="contract":r["symbol"]="GCZ6"
    if defect=="old_day":r["date"]="2026-07-17"
    if defect=="excluded_previous":memory.metadata["2026-07-20"]["excluded_main"]=True
    if defect=="too_few":r=r.iloc[:19]
    if defect=="wrong_phase":r["phase"]="COUNTER"
    a=memory.assess(q,r,"analogue_hot")
    b=memory.assess(q,variant="analogue_place")
    assert not a["neighbors"]["hot_used"]
    assert np.array_equal(a["whole_vector"],b["whole_vector"])


def test_phase_matching_and_missing_mask_are_explicit():
    memory=machine();q=query();q["x_context_alignment"]=np.nan
    x=memory.scale(feature_vector(q))[0]
    assert x[8+3]==1
    a=memory.assess(q)
    assert all(":DRIVE:" in oid for oid in a["neighbors"]["neighbor_origin_ids"])


def test_training_prior_is_explicitly_nonissued_and_future_bank_is_rejected():
    memory=machine();q=row(2)
    with pytest.raises(ValueError):memory.assess(q)
    a=memory.assess(q,diagnostic_training_prior=True)
    assert not a["neighbors"]["issued"]
    assert not a["neighbors"]["neighbor_origin_ids"]
    assert a["neighbors"]["prior_weight"]==1
    with pytest.raises(TypeError):memory.assess({**query(),"t_ns":float(query()["t_ns"])})


def test_coherence_audit_catches_separate_head_contradiction():
    a=machine().assess(query())
    p=a["path"].copy();p[1]=[1,0,0,0,0,0,0]
    with pytest.raises(AssertionError):mixture_coherence(p[None],a["retention"][None],a["q_clean"][None])


def test_first_episode_is_selected_before_completed_label_filter():
    rows=[]
    for i,known in [(0,False),(1,True)]:
        for action in ("continuation_1r","continuation_2r","counter_1r","counter_2r"):
            rows.append(dict(origin_id=f"q{i}",episode_id="same",action_id=action,t_ns=BASE+i*NS,
                full_horizon_known=known,economic_status="COMPLETE",clean_reward_R=1.,economic_reward_R=.7,
                clean_state_index=0 if known else -1,retention_state_index=2 if known else -1,
                release_ns=BASE+(i+300)*NS,economic_release_ns=BASE+(i+301)*NS))
    f=pd.DataFrame(rows).sort_values(["t_ns","action_id"]).reset_index(drop=True)
    origins,_=whole_origins(f)
    assert origins.first_issued_episode.tolist()==[True,False]
    assert origins.whole_known.tolist()==[False,True]
    assert not (origins.first_issued_episode & origins.whole_known).any()
