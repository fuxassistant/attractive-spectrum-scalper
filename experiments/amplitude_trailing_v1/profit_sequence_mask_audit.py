"""Exhaust executable ticks independently of the frozen upper-bound expert test."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import Checks, NS, _sha


@lru_cache(None)
def reachable(target, initial, risk80, activation100, distance100, floor100):
    # A price unit is 1/8000 USD. Then every archived price, risk, threshold and
    # floor is integral, including R=.0125*integer combined with a percentage.
    tick=800;fee=2400
    for mark in range(initial+1,target):
        if mark*tick-fee<risk80*activation100:continue
        cap=mark-1
        candidate=-((risk80*distance100-mark*tick)//tick)
        if floor100 is not None:
            floor=-((-fee-risk80*floor100)//tick)
            if floor>cap:continue
            candidate=max(candidate,floor)
        if min(candidate,cap)>initial:
            return True
    return False


def audit(source,sequence,output):
    cfg=json.loads((source/'protocol.json').read_text())['config']
    folder=sequence/'development_feasibility'
    m=pd.read_parquet(folder/'feasible_gates.parquet')
    if m.date.max()>='2026-03-01' or cfg['fee']!=.3 or cfg['tick']!=.1:raise ValueError('Outside finite audit contract')
    check=Checks();n=excluded=0
    cols=['date','origin_ns','gate_ns','side','scale_s','target_frac','entry_price','target_px','stop_px','risk','fill_offset']
    for date,section in m.groupby('date'):
        raw=pd.read_parquet(source/'days'/(date+'.parquet'),columns=cols)
        keys=cols[:6]
        panel=section.merge(raw,on=keys,validate='one_to_one')
        if len(panel)!=len(section):raise ValueError('Inexact join')
        tar=np.rint(10*panel.side*(panel.target_px-panel.entry_price)).astype(int)
        stop=np.rint(10*panel.side*(panel.stop_px-panel.entry_price)).astype(int)
        r80=np.rint(panel.risk*80).astype(int)
        check('integer_risk',np.isclose(r80.to_numpy()/80,panel.risk,rtol=0,atol=1e-8))
        fill=panel.origin_ns+panel.fill_offset
        for arm,activation,width,floor,age in cfg['treatments']:
            if activation<0:
                check('hard_always_available',panel['can_'+arm]);continue
            earliest=np.maximum(panel.gate_ns,fill+round(age*NS))+round(cfg['latency_ms']*1e6)
            time_ok=earliest<fill+540*NS
            flags=np.array([reachable(t,s,r,round(100*activation),round(100*width),None if floor is None else round(100*floor))
                            for t,s,r in zip(tar,stop,r80)])&time_ok
            check('exhaustive_'+arm,flags==panel['can_'+arm],[date,arm]);excluded+=int((~flags).sum());n+=len(flags)
    receipt=json.loads((folder/'receipt.json').read_text())
    check('total_exclusions',excluded==receipt['impossible_plan_rows'])
    res=dict(**check.record(),gates=len(m),active_gate_arm_pairs=n,excluded=excluded,
             distinct_enumerated_geometries=reachable.cache_info().currsize,
             first_date=m.date.min(),last_date=m.date.max(),mask_hash=_sha(folder/'feasible_gates.parquet'))
    output.mkdir(exist_ok=True,parents=True);(output/'expert_feasibility_audit.json').write_text(json.dumps(res,indent=2))
    return res


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','sequence','out']:p.add_argument(n,type=Path)
    a=p.parse_args();r=audit(a.source,a.sequence,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
