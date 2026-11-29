"""Independent pre-2023 cash/coverage reconstruction for saved spot OOF decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json


def direct(actions,x,y,primary_cost):
    n=len(actions);row=np.arange(n);action=np.maximum(actions,0)
    z=y.reshape(n,108,12)[row,action].astype(np.float64)
    g=x.reshape(n,6,16)[row,action//18];risk=np.maximum(.2,.25*g[:,0].astype(float))
    if np.any((actions>=0)&~np.isfinite(g).all(axis=1)):raise ValueError("Policy used unsupported prefix")
    sent=actions>=0;filled=sent&(z[:,0]==1);unknown=sent&(z[:,0]==2)
    miss=sent&(z[:,0]==0)
    base=np.where(filled,z[:,1]-primary_cost,0.)
    # Standing barriers for a known fill may finish even when the close-signal path is censored.
    started=sent&np.isfinite(z[:,4]);s_known=(~sent)|miss|(np.isfinite(z[:,8])&np.isfinite(z[:,9]))
    sl=np.where(sent&~miss&s_known,z[:,8]-primary_cost*started,0.)
    su=np.where(sent&~miss&s_known,z[:,9]-primary_cost*started,0.)
    if np.any(su+1e-7<sl):raise ValueError("Invalid standing order bounds")
    return dict(cash=base,fill=filled,unknown=unknown,miss=miss,placed=sent,
                standing_low=sl,standing_high=su,standing_unknown=~s_known,
                standing_ambiguous=s_known&(su-sl>1e-6),
                strict=filled&(z[:,1]-primary_cost>=.5*risk)&(z[:,2]<=.75*risk)&(z[:,3]<=risk),
                favorable=filled&(z[:,1]-primary_cost>0)&(z[:,2]<=1.5*risk)&(z[:,3]<=2*risk),
                sensitivity1=base-np.where(unknown,risk,0.),sensitivity2=base-np.where(unknown,2*risk,0.),
                fill_offset=z[:,4],hold=z[:,5])


def main():
    ap=argparse.ArgumentParser();ap.add_argument("tapes",type=Path);ap.add_argument("study",type=Path)
    a=ap.parse_args();selection=json.loads((a.study/"frozen_spec.json").read_text())
    methods=selection["frozen_methods"];all_years=range(2018,2023);rows=[];matched=[]
    comparisons=0;cash_err=0.;years=[];conf=json.loads((a.study/"contract.json").read_text())
    for year in all_years:
        fd=a.study/"folds"/str(year);receipt=json.loads((fd/"complete.json").read_text())
        if receipt["fit_years"]!=list(range(year-5,year)) or receipt["tested"]!=year:raise ValueError("Unsafe chronology")
        if receipt["choices_sha256"]!=sha256(fd/"decisions.parquet") or receipt["daily_sha256"]!=sha256(fd/"daily.parquet"):
            raise ValueError("Fold checksums differ")
        path=a.tapes/f"{year}.npz"
        if receipt["source_sha256"]!=sha256(path):raise ValueError("Input tape checksum changed")
        with np.load(path,allow_pickle=False) as f:m,x,y=f["minute"],f["x"],f["y"]
        choices=pd.read_parquet(fd/"decisions.parquet");summary=pd.read_parquet(fd/"daily.parquet")
        if not np.array_equal(m,choices.minute):raise ValueError("Action clock mismatch")
        # Derive accounts from exact within-day 12-minute residues, independently of phase().
        ph=((m%1440)%12==9).astype(int)
        if not np.all(np.isin((m%1440)%12,[3,9])):raise ValueError("Invalid organizer")
        k,inv=np.unique(m//1440*2+ph,return_inverse=True);record={};base_fee=conf["cfg"]["primary_fee"]
        for name in choices.columns[1:]:
            v=direct(choices[name].to_numpy(),x,y,base_fee)
            if name in methods:record[name]=v
            for p in (0,1):
                done=v["fill"]&(ph==p)
                open_ns=m[done]+v["fill_offset"][done];finish=open_ns+v["hold"][done]
                if len(finish)>1 and np.any(open_ns[1:]<finish[:-1]):raise ValueError("Overlapping fills in one phase account")
            for cost in conf["cfg"]["costs"]:
                ref=summary[(summary.method==name)&(summary.fee==cost)].sort_values(["day","phase"])
                for key in ("cash","fill","unknown","miss","placed","standing_low","standing_high",
                            "standing_unknown","standing_ambiguous"):
                    src=v[key]
                    if key=="cash":src=src+(base_fee-cost)*v["fill"]
                    if key.startswith("standing_") and key in ("standing_low","standing_high"):
                        # For standing cash use its own terminality and actual entry status.
                        act=choices[name].to_numpy();used=np.maximum(act,0)
                        stand=y.reshape(len(m),108,12)[np.arange(len(m)),used]
                        knew=(act>=0)&(stand[:,0]!=0)&np.isfinite(stand[:,8])&np.isfinite(stand[:,9])&np.isfinite(stand[:,4])
                        src=src+(base_fee-cost)*knew
                    actual=np.bincount(inv,weights=src,minlength=len(k));expected=ref[key].to_numpy()
                    error=float(np.max(np.abs(expected-actual)))
                    if error>2e-4:raise AssertionError((year,name,cost,key,error))
                    cash_err=max(cash_err,error);comparisons+=len(actual)
            if name in methods:
                for p in (0,1):
                    sel=ph==p
                    rows.append(dict(year=year,phase=p,method=name,slots=int(sel.sum()),missing=int(v["unknown"][sel].sum()),
                        completed_fills=int(v["fill"][sel].sum()),known_cash=float(v["cash"][sel].sum()),
                        missing_at_minus1R=float(v["sensitivity1"][sel].sum()),missing_at_minus2R=float(v["sensitivity2"][sel].sum())))
        baseline=record["mechanical_24m"]
        for name,v in record.items():
            ok=~(v["unknown"]|baseline["unknown"])
            for p in (0,1):
                shared=ok&(ph==p)
                matched.append(dict(year=year,phase=p,method=name,common_known=int(shared.sum()),
                    policy_cash=float(v["cash"][shared].sum()),mechanical_cash=float(baseline["cash"][shared].sum()),
                    unknown_either=int((~ok&(ph==p)).sum())))
        years.append(year)
    out=a.study/"verification";out.mkdir(exist_ok=False)
    pd.DataFrame(rows).to_csv(out/"missing_path_sensitivity.csv",index=False)
    pd.DataFrame(matched).to_csv(out/"paired_mechanical.csv",index=False)
    write_json(out/"receipt.json",dict(status="PASS",years=years,day_phase_metric_comparisons=comparisons,
             max_absolute_deviation=cash_err,code_sha256=sha256(Path(__file__)),
             note="Adverse missing-path scenarios are assumed penalties, not bounds on unobserved quotes."))


if __name__=="__main__":main()
