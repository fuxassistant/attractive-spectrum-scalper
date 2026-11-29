"""Independent earliest-known-fill coverage and post-signal OOF cash replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import write_json,sha256
from .spot_learn import read_year


def main():
    p=argparse.ArgumentParser()
    for k in ("tapes","signals","learning"):p.add_argument(k,type=Path)
    a=p.parse_args();counts=[];errors=0.;checked=0;early_total=0
    for yr in range(2012,2023):
        m,x,raw,_=read_year(a.tapes,yr,"fit")
        raw=raw.reshape(len(m),108,12)
        sd=a.signals/str(yr);slots=pd.read_parquet(sd/"slots.parquet");g=slots.gate.to_numpy()
        e=pd.read_parquet(sd/"states.parquet",columns=["minute","event_minute","action","side","width"])
        y=pd.read_parquet(sd/"outcomes.parquet")
        if not np.array_equal(m,slots.minute) or not e[["minute","action"]].equals(y[["minute","action"]]):raise ValueError("Bad source state keys")
        row=np.searchsorted(m,e.minute);act=e.action.to_numpy()
        # All known first-stage directional signals had a next open, even if their later exit was censored.
        fb=raw[:,:,4];directional=(np.arange(108)%3)<2
        earliest=np.where(np.isfinite(fb)&directional,fb,99).min(axis=1)
        known=earliest<99
        if not np.array_equal(g[known],earliest[known]):raise ValueError("An earlier observed direction can execute")
        built=np.zeros((len(m),108),bool);built[row,act]=True
        exact=(fb==earliest[:,None])&directional[None,:]&known[:,None]
        if np.any(exact&~built) or np.any(built&np.isfinite(fb)&~exact):raise ValueError("Wrong support of actionable direction")
        if not np.array_equal(e.event_minute.to_numpy(),m[row]+g[row]):raise ValueError("Decision clock differs from completed bar")
        if not np.allclose(y.iloc[:,2:].to_numpy(),raw[row,act],equal_nan=True):raise ValueError("Foreign outcome table")
        early_total+=int(exact.sum());counts.append(dict(year=yr,known_earliest=int(known.sum()),known_trigger_actions=int(exact.sum()),states=len(e)))
        if yr<2018:continue
        q=pd.read_parquet(a.learning/str(yr)/"row_choices.parquet");ref=pd.read_parquet(a.learning/str(yr)/"daily.parquet")
        if not np.array_equal(q.minute,m):raise ValueError("OOF origin mismatch")
        day=m//1440;phase=((m%1440)%12==9).astype(int)
        keys,inv=np.unique(2*day+phase,return_inverse=True)
        for name in q.columns[1:]:
            proposed=q[name].to_numpy();take=proposed>=0;ii=np.maximum(proposed,0)
            if np.any(m[take]!=e.minute.to_numpy()[ii[take]]):raise ValueError("Action selected from another origin")
            band=np.maximum(.2,.25*e.width.to_numpy()[ii])
            v=raw[np.arange(len(m)),act[ii]]
            closed=take&(v[:,0]==1);unknown=take&(v[:,0]==2)
            for cost in (.20,.50,.80):
                net=np.where(closed,v[:,1].astype(float)-cost,0)
                gross_low=np.where(take&np.isfinite(v[:,8]),v[:,8].astype(float)-cost,0)
                gross_hi=np.where(take&np.isfinite(v[:,9]),v[:,9].astype(float)-cost,0)
                sig=ref[(ref.method==name)&(ref.fee==cost)].sort_values(["day","phase"])
                arrays=dict(cash=net,fill=closed,unknown=unknown,placed=take,standing_low=gross_low,standing_high=gross_hi)
                for k,val in arrays.items():
                    prediction=np.bincount(inv,weights=val,minlength=len(keys));maxerr=np.max(abs(prediction-sig[k].to_numpy()))
                    if maxerr>2e-4:raise AssertionError((yr,name,cost,k,maxerr))
                    errors=max(errors,float(maxerr));checked+=len(keys)
    write_json(a.learning/"independent_verification.json",dict(status="PASS",years=counts,
           earliest_known_live_actions=early_total,day_phase_metrics_compared=checked,max_abs_error=errors,
           code_sha256=sha256(Path(__file__)),description="Independent original annual oracle tensor audited against earliest completed-bar actionable set, saved event clocks, all direct outcome columns and OOF cash/standing bounds by account."))


if __name__=="__main__":main()
