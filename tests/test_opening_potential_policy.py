import numpy as np
import pandas as pd

from experiments.opening_potential_v1.run import ACTIONS, fixed_slots, policy_replay, adapt_means


def fixture():
    rows=[]
    for origin,seconds in enumerate((0,120,400)):
        for k,action in enumerate(ACTIONS):
            rows.append(dict(origin_id=f'o{origin}',episode_id=f'e{origin}',date='2026-08-24',
                symbol='GCZ6',split='test',phase='DRIVE',excluded_main=False,
                t_ns=seconds*10**9,action_id=action,side=1,physical_side=1 if k<2 else -1,
                take_R=1+k%2,risk_per_oz=2.,economic_status='COMPLETE',
                economic_reward_R=-1. if k==0 else 2.,economic_reward_usd_oz=-2. if k==0 else 4.,
                clean_reward_R=-.7 if k==0 else 3.,clean_reward_usd_oz=-1.4 if k==0 else 6.,
                economic_entry_ns=seconds*10**9+1,economic_exit_ns=(seconds+50)*10**9,
                release_ns=(seconds+300)*10**9,economic_release_ns=(seconds+300)*10**9,
                full_horizon_known=True))
    return pd.DataFrame(rows)


def test_decision_slots_do_not_depend_on_future_and_never_overlap():
    f=fixture()
    assert fixed_slots(f)==['o0','o2']
    f.loc[:,'economic_status']='CENSORED'
    f.loc[:,'clean_reward_R']=100000
    assert fixed_slots(f)==['o0','o2']


def test_policy_chooses_estimated_value_not_oracle_and_can_wait():
    f=fixture(); p={'sequence__q_economic':np.tile([.2,-.1,-.2,-.2],3)}
    trace,metrics=policy_replay(f,p,dict(decision_spacing_seconds=331,minimum_predicted_economic_R=.05))
    actual=trace.loc[trace.variant.eq('sequence')&trace.control.eq('model')]
    assert actual.action_id.tolist()==['continuation_1r']*2
    assert actual.economic_reward_R.sum()==-2
    p['sequence__q_economic'][:]=-.1
    trace,_=policy_replay(f,p,dict(decision_spacing_seconds=331,minimum_predicted_economic_R=.05))
    assert not trace.loc[trace.control.eq('model'),'selected'].any()


def test_unknown_selected_obligation_is_not_zero_and_blocks_day():
    f=fixture(); f.loc[0,'economic_status']='CENSORED'
    f.loc[0,['economic_reward_R','economic_reward_usd_oz']]=np.nan
    p={'sequence__q_economic':np.tile([.2,-.1,-.2,-.2],3)}
    trace,metrics=policy_replay(f,p,dict(decision_spacing_seconds=331,minimum_predicted_economic_R=.05))
    m=next(x for x in metrics if x['variant']=='sequence' and x['control']=='model')
    assert m['selected']==1 and m['unresolved']==1 and not m['complete_replay']
    assert m['economic_total_usd_oz'] is None


def test_delayed_residual_memory_cannot_see_future_answers():
    f=fixture();f['t_ns']+=pd.Timestamp('2026-08-24T12:00:00Z').value
    f['release_ns']+=pd.Timestamp('2026-08-24T12:00:00Z').value
    f['economic_release_ns']=f.release_ns
    def predictions():
        return dict(sequence__q_clean=np.zeros(len(f)),sequence__q_economic=np.zeros(len(f)),
                    sequence__path=np.ones((len(f),7))/7,sequence__retention=np.ones((len(f),5))/5)
    p=predictions();r=adapt_means(f,p,dict(minimum_episodes=1,prior_episodes=2))
    assert (r.max_feedback_ns<r.t_ns).all()
    assert np.all(p['sequence_recent2__q_clean'][:8]==0)
    old=p['sequence_recent2__q_clean'].copy()
    f.loc[f.origin_id.eq('o2'),'clean_reward_R']=100000
    again=predictions();adapt_means(f,again,dict(minimum_episodes=1,prior_episodes=2))
    np.testing.assert_array_equal(old,again['sequence_recent2__q_clean'])
