from itertools import permutations
import json

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.profit_economics_audit import (
    ARMS, KEYS, NS, ROLES, audit, shuffled_moments,
)
from experiments.amplitude_trailing_v1.verify import _sha


def test_frequency_control_analytic_moments_with_duplicate_actions():
    pnl=np.array([[-2.,0.,4.],[1.,2.,3.],[-1.,8.,0.],[-2.,2.,0.]])
    acts=np.array([0,1,2,1]);n=len(acts)
    perm=np.array([(pnl[np.arange(n),a]-pnl[:,0]).sum() for a in permutations(acts)])
    assert np.allclose(shuffled_moments(acts,pnl),[perm.mean(),perm.var()])
    assert shuffled_moments(np.zeros(n,dtype=int),pnl)==(0.,0.)


def test_slots_censor_grades_and_frequency_support(tmp_path):
    # Artificial quote-independent fixtures; no stored evaluation corpus is accessed.
    study=tmp_path/'study';d=study/'days';d.mkdir(parents=True)
    final=tmp_path/'final';final.mkdir()
    ec=tmp_path/'economics';ec.mkdir()
    day='2026-03-02';start=pd.Timestamp(day+' 08:15',tz='UTC').value
    src=[]
    for i,(status,gate,pay) in enumerate([(1,True,-1.),(1,False,1.),(2,False,np.nan),(0,False,np.nan),(3,False,np.nan)]):
        clock=start+i*120*NS
        z=dict(date=day,origin_ns=clock,side=1,scale_s=360,target_frac=.85,gate_ns=clock+NS*5 if gate else -1,
               relative_position=.3,status=status,fill_offset=200_000_000 if status in (1,2) else -1,risk=1.)
        for a in ARMS:
            z['net_'+a]=pay if a=='hard' or not gate else .80;z['dd_'+a]=.5;z['mae_'+a]=.5
        src.append(z)
    pd.DataFrame(src).to_parquet(d/(day+'.parquet'),index=False)
    dec=pd.DataFrame(src[:1])[KEYS+['gate_ns']].assign(organizer=True,phase=0,hard=0,fixed=1,best_development=1,selected=1)
    dec.to_parquet(final/'evaluation_decisions.parquet',index=False)
    def dump(path,obj):path.write_text(json.dumps(obj))
    dump(final/'seal.json',dict(choice_sha=_sha(final/'evaluation_decisions.parquet'),sealed_utc='A'))
    dump(final/'score_receipt.json',dict(seal_sha=_sha(final/'seal.json'),scored_utc='B'))
    dump(final/'prepared.json',dict(evaluation_dates=[day]))
    dump(ec/'receipt.json',dict(evaluation=_sha(final/'score_receipt.json'),common_complete_gates=1))
    rows=[];pr=[]
    for role in ROLES:
        for ph in range(6):
            net,diff=(((-1.,0.) if role=='hard' else (.8,1.8)) if ph==0 else (1.,0.) if ph==1 else (0.,0.))
            rows.append(dict(date=day,phase=ph,role=role,slots=60+int(ph==0),reached=int(ph==0),unknown=int(ph==2),known_pnl=net,paired_delta=diff))
        avg=0 if role=='hard' else .3
        pr.append(dict(role=role,account_equivalent_pnl=avg,paired_gain=avg,unknown=1,gates=1,slots=361))
    pd.DataFrame(rows).to_csv(final/'account_days_by_phase.csv',index=False)
    pd.DataFrame(pr).to_csv(ec/'primary.csv',index=False)
    pd.DataFrame(dict(iteration=[0,1,2],mean_account_delta=[.3,.3,.3])).to_csv(ec/'same_frequency_controls.csv',index=False)
    receipt=audit(study,final,ec,tmp_path/'out')
    assert receipt['status']=='PASS'
    sel=next(h for h in receipt['roles'] if h['role']=='selected')
    assert [sel[k] for k in ['eligible','idle_ineligible','unknown','known_unfilled','known_fills','strict','favorable']]==[5,356,1,2,2,2,2]
    assert receipt['matched_control']['gates_in_nonconstant_strata']==0
