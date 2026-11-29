"""Replay three distinct risk paths at every identical entry, preserving unknowns."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from .dataset import OUT
from experiments.brick_risk_player.build import tape
from experiments.poi_reversal_cost.contact import exit_contact
from experiments.landmark_level_routes.paths import index_at

CAPS=(2,4,8)


def day_caps(item):
    day,g=item;data=tape(day);rows=[]
    for r in g.itertuples():
        record={"id":r.id}
        raw,t,b,a,seg=data
        i=index_at(raw,t,seg,r.signal)
        assert i>=0
        actual=(a[i]+b[i])/20
        center=actual+r.side*(r.remain+.5)
        assert abs(2*center-round(2*center))<1e-7
        center=round(2*center)/2
        for cap in (2,8):
            p,e,k=exit_contact(data,r.signal,r.deadline,r.side,center,float(cap))
            record.update({f"pnl{cap}":p,f"end{cap}":e,f"kind{cap}":k})
        rows.append(record)
    return rows


def run():
    f=pd.concat([pd.read_parquet(OUT/name) for name in ["rows.parquet","forward_all_rows.parquet"]],ignore_index=True)
    with ThreadPoolExecutor(2) as executor:
        more=[r for d in executor.map(day_caps,f.groupby("day")) for r in d]
    f=f.merge(pd.DataFrame(more),on="id",validate="one_to_one")
    states=f[[f"kind{k}" for k in CAPS]].to_numpy()
    observed=np.all(states>=0,axis=1)&f.ret.notna().to_numpy()
    stopped=(states==2)
    # At the same filled entry a larger cap cannot have stopped before a smaller one.
    assert not (observed[:,None]&(stopped[:,1:]>stopped[:,:-1])).any()
    valid_return=(states==1)|(states==2)
    valid_miss=(states==0)|(states==2)
    observed&=np.where(f.ret.eq(1),np.all(valid_return,axis=1),np.all(valid_miss,axis=1))
    f["path_class"]=np.where(observed,stopped.sum(1)+np.where(f.ret.eq(1),0,4),-1)
    f.to_parquet(OUT/"paths.parquet",index=False)
    print(f.groupby(["split","path_class"]).size().to_string(),flush=True)


if __name__=="__main__":run()
