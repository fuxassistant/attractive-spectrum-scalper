from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments.context_risk_v1.model import contextualize,make_episodes,score_entries,NS
from experiments.scenario_lab_v1.manager import run_manager,ManagerConfig

CFG=json.loads((Path(__file__).resolve().parents[1]/'experiments/context_risk_v1/config.json').read_text())


def episode_fixture():
    rows=[];dates=pd.bdate_range('2026-01-05',periods=24).strftime('%Y-%m-%d').tolist()
    for day,date in enumerate(dates):
        for j in range(8):
            start=pd.Timestamp(date,tz='UTC').value+(9*3600+j*1800)*NS
            for variant,duration in [('take',30),('trail',900)]:
                rows.append(dict(date=date,scenario='slow:trend_pullback:'+variant,
                    entry_ns=start,exit_ns=start+duration*NS,exit_available_ns=start+duration*NS+100_000_000,
                    net=(-2. if day>=20 else 1.),side=1,structure=10.,risk=2.,h=3.,outcome_observed=True))
    return contextualize(pd.DataFrame(rows),dates)


def test_feedback_and_occupancy_wait_for_fill_clock():
    rows=pd.DataFrame([
        dict(scenario='A',date='d',entry_ns=0,exit_ns=10*NS,exit_available_ns=11*NS,net=10.),
        dict(scenario='A',date='d',entry_ns=10*NS,exit_ns=12*NS,exit_available_ns=13*NS,net=1.),
        dict(scenario='A',date='d',entry_ns=14*NS,exit_ns=15*NS,exit_available_ns=16*NS,net=1.)])
    scored,_=run_manager(rows,ManagerConfig(n_min=1,kill=False))
    assert not scored.taken.iloc[1]  # winner's exit decision is not yet its fill
    assert scored.taken.iloc[2]
    occupied,_=run_manager(rows,ManagerConfig(gate=False))
    assert occupied.taken.tolist()==[True,False,True]


def test_unresolved_mark_cannot_create_profitable_memory():
    rows=pd.DataFrame([
        dict(scenario='A',date='d',entry_ns=0,exit_ns=NS,net=1e9,outcome_observed=False),
        dict(scenario='A',date='d',entry_ns=2*NS,exit_ns=3*NS,net=-1.,outcome_observed=True)])
    scored,_=run_manager(rows,ManagerConfig(n_min=1,kill=False))
    assert not scored.taken.any()


def test_sibling_variants_are_one_episode_with_common_maturity():
    f=episode_fixture().iloc[:2]
    e=make_episodes(f,CFG)
    assert len(e)==1 and e.siblings.iloc[0]==2
    assert e.available_ns.iloc[0]==f.entry_ns.iloc[0]+2400*NS+100_000_000
    f.loc[f.index[1],'outcome_observed']=False
    assert make_episodes(f,CFG).empty


def test_context_score_is_prefix_invariant_and_ignores_query_outcome():
    f=episode_fixture();e=make_episodes(f,CFG)
    query=f[f.day>=20].drop_duplicates(['date','entry_ns']).iloc[:10].copy()
    full=score_entries(query,e,CFG)
    prefix=score_entries(query,e[e.available_ns<=query.entry_ns.max()],CFG)
    columns=['context20','hot2','hot2_flow','previous_session','tail20','parent_n','max_used_feedback_ns']
    pd.testing.assert_frame_equal(full[columns],prefix[columns])
    changed=query.copy();changed['net']=1e12;changed['mfe']=1e12;changed['exit_ns']+=1000000*NS
    blind=score_entries(changed,e,CFG)
    pd.testing.assert_frame_equal(full[columns],blind[columns])
    assert (full.max_used_feedback_ns<=full.entry_ns).all()
    assert np.array_equal(full.hot2,full.hot2_flow)  # explicit missing-flow fallback


def test_recent_deterioration_changes_risk_after_maturity_only():
    f=episode_fixture();e=make_episodes(f,CFG)
    query=f[f.day>=20].drop_duplicates(['date','entry_ns'])
    scores=score_entries(query,e,CFG)
    assert scores.hot2.iloc[0]==1.
    assert (scores.hot2.iloc[-8:]<1).any()
    early=e.copy()
    # Corrupt outcomes not yet known at the first query; its action must not change.
    early.loc[early.available_ns>query.entry_ns.iloc[0],'utility']=-1e9
    first=score_entries(query.iloc[:1],early,CFG)
    assert first.hot2.iloc[0]==scores.hot2.iloc[0]


def test_session_mapping_respects_us_uk_dst_difference():
    dates=['2026-02-10','2026-03-10','2026-04-10']
    rows=[]
    for date in dates:
        rows.append(dict(date=date,scenario='slow:trend_pullback:trail',
            entry_ns=pd.Timestamp(date+'T12:30:00Z').value,structure=10.,h=3.))
    frame=contextualize(pd.DataFrame(rows),dates)
    assert frame.session.tolist()==[1,2,2]


def test_flow_uses_availability_and_masks_epoch_break(tmp_path):
    from experiments.context_risk_v1.run import add_flow
    t=pd.Timestamp('2026-02-10T10:00:00Z').value
    seconds=pd.DataFrame(dict(available_ns=[t-60*NS,t-NS,t+NS],epoch=[1,1,1],valid=[True]*3,
        book_valid=[True]*3,age_ns=[0]*3,c_trade_buy=[0.,12.,100000.],c_trade_sell=[0.,4.,999999.]))
    path=tmp_path/'seconds.parquet';seconds.to_parquet(path,index=False)
    frame=pd.DataFrame([dict(date='2026-02-10',entry_ns=t,side=1)])
    capture={'2026-02-10':[dict(market=str(tmp_path))]}
    out=add_flow(frame,capture,CFG)
    assert out.flow.iloc[0]==1 and out.flow_value.iloc[0]==.5
    assert out.flow_available_ns.iloc[0]==t-NS
    seconds.loc[1,'epoch']=2;seconds.to_parquet(path,index=False)
    assert add_flow(frame,capture,CFG).flow.iloc[0]==-2


def test_daily_risk_metrics_include_wait_days():
    from experiments.context_risk_v1.run import metrics
    d=pd.DataFrame(dict(date=['2026-01-05','2026-01-07'],net=[1.,-2.]))
    m=metrics(d,np.ones(2),['2026-01-05','2026-01-06','2026-01-07'])
    assert m['daily']['2026-01-06']==0
    assert m['net']==-1. and len(m['daily'])==3


def test_previous_session_does_not_skip_an_empty_scheduled_block():
    f=episode_fixture();e=make_episodes(f,CFG)
    query=f[f.day.eq(20)].iloc[:1].copy()
    query['entry_ns']=pd.Timestamp(query.date.iloc[0]+'T17:30:00Z').value
    query['session']=3;query['block']=query.day*4+3
    # Fixture has London observations, but none in this day's overlap/NY.
    s=score_entries(query,e,CFG)
    assert s.previous_session_n.iloc[0]==0
    assert not s.previous_session_updated.iloc[0]


def test_compact_drawdown_preserves_path_order_and_variable_size():
    from experiments.context_risk_v1.report import compact_mtm
    paths=[np.array([0.,10.,-5.,2.]),np.array([0.,-5.,10.,2.]),np.array([0.,8.,-7.,-2.])]
    sizes=[.5,1.,.25];rows=[];marks=[0.];cash=0.
    for path,q in zip(paths,sizes):
        rows.append(dict(net=path[-1],future_min_mark=path.min(),future_max_mark=path.max(),
            future_intratrade_drawdown=(np.maximum.accumulate(path)-path).max()))
        marks.extend(cash+q*path);cash+=q*path[-1]
    final,dd=compact_mtm(pd.DataFrame(rows),sizes)
    marks=np.array(marks)
    assert final==cash and dd==(np.maximum.accumulate(marks)-marks).max()
    # Equal MFE and MAE do not imply equal drawdown: chronological order matters.
    assert rows[0]['future_intratrade_drawdown']!=rows[1]['future_intratrade_drawdown']
