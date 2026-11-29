"""Independent raw close/open trade replay and aggregate checks after the secondary seal."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_bars import MENU
from .spot_tail_prospective_x import raw_years


def replay(op,cl,side,low,high,tactic):
    n=len(op);idx=np.arange(n);W=high-low;edge=np.where(side>0,low,high)
    plan=MENU[tactic];R=np.maximum(.20,.25*W);price=op[:,0]
    stop=side*(edge-side*plan[:,3]*W-price);goal=side*(edge+side*plan[:,2]*W-price)
    expr=lambda price_series:side*(price_series-price)
    before=np.isfinite(price);pending=np.zeros(n,bool);cash=np.full(n,np.nan);worst=np.full(n,np.nan);give=np.full(n,np.nan)
    hi=np.zeros(n);adverse=np.zeros(n);retrace=np.zeros(n)
    for j in range(op.shape[1]):
        before&=np.isfinite(op[:,j]);opening=expr(op[:,j]);closing=expr(cl[:,j]);
        hi[before]=np.maximum(hi[before],opening[before]);adverse[before]=np.maximum(adverse[before],-opening[before])
        retrace[before]=np.maximum(retrace[before],hi[before]-opening[before]);exit_now=before&(pending|(j==plan[:,4]))
        cash[exit_now]=opening[exit_now];worst[exit_now]=adverse[exit_now];give[exit_now]=retrace[exit_now]
        before&=~exit_now
        hi[before]=np.maximum(hi[before],closing[before]);adverse[before]=np.maximum(adverse[before],-closing[before]);retrace[before]=np.maximum(retrace[before],hi[before]-closing[before])
        pending=before&((closing<=stop)|(closing>=goal))
        proposal=hi-plan[:,6]*R;amend=before&~pending&(plan[:,5]>=0)&(hi-.50>=plan[:,5]*R)&(proposal<closing)
        stop[amend]=np.maximum(stop[amend],proposal[amend])
    # Annual tape persists decoded marks in float32, and its original accounting subtracts the fee in this dtype.
    return cash.astype('f4')-.50,worst.astype('f4'),give.astype('f4')


def main():
    p=argparse.ArgumentParser();p.add_argument("work",type=Path);p.add_argument("xdata",type=Path);a=p.parse_args()
    state=json.loads((a.work/"before_secondary_y.json").read_text());seal=a.work/"sealed_choices"/"all_years_sealed.json";score=a.work/"score"
    if sha256(seal)!=state["sealed_choices_sha256"] or sha256(Path(__file__).with_name('spot_tail_secondary_score.py'))!=state["secondary_outcome_program"]:raise ValueError("Secondary evidence changed")
    f=pd.read_parquet(score/"evaluated_orders.parquet");rows=[];ref=pd.read_csv(score/"economic.csv");total=0
    for yr,raw,raw_sha in raw_years():
        if yr==2022:continue
        d=pd.read_parquet(a.xdata/str(yr)/"states.parquet",columns=["minute","action","lower","upper","side","risk","event"])
        q=f[f.year.eq(yr)].reset_index(drop=True)
        for k in ["minute","event","action","side","risk"]:
            if not np.array_equal(q[k],d[k]):raise ValueError(("Changed selected action",yr,k))
        times=d.event.to_numpy()[:,None]+np.arange(10)
        rr=raw.set_index(raw.timestamp_ms//60000).reindex(times.ravel())[["open","close"]].to_numpy().reshape(len(d),10,2)
        cash,mae,give=replay(rr[:,:,0],rr[:,:,1],d.side.to_numpy(),d.lower.to_numpy(),d.upper.to_numpy(),d.action.to_numpy()%18//3)
        ok=np.isfinite(cash);risk=d.risk.to_numpy()
        strict=ok&(cash>=.5*risk)&(mae<=.75*risk)&(give<=risk);fav=ok&(cash>0)&(mae<=1.5*risk)&(give<=2*risk)
        for name,val in (("ok",ok),("strict",strict),("favorable",fav)):
            if not np.array_equal(val,q[name]):raise ValueError(("Independent economic class mismatch",yr,name,np.flatnonzero(val!=q[name])[:5]))
        for name,val in (("net",cash),("mae",mae)):
            if not np.allclose(val,q[name],equal_nan=True,rtol=0.,atol=1.e-6):raise ValueError(("Independent payout mismatch",yr,name))
        total+=len(q);rows.append(dict(year=yr,signals=len(q),known=int(ok.sum()),raw_rows=len(raw),raw_sha256=raw_sha))
    near=f[f.near_wall&f.complete].copy();usable=near[near.groupby(["year","group"]).ok.transform("all")]
    sums=[]
    for ph,z in usable.groupby("phase"):
        for n in ("geometry","full","uniform","unfiltered"):
            check=ref[(ref.year==0)&(ref.phase==ph)&(ref.policy==n)].iloc[0];w=~z[n+"_veto"] if n in ("geometry","full") else (.8 if n=="uniform" else 1.)
            amounts=z.net.to_numpy(np.float64);dollars=(amounts*w).sum();T=np.maximum(1.,1.5*z.risk.to_numpy(np.float64));loss=((amounts<=-T)*w).sum();gain=((amounts>=T)*w).sum()
            if not np.allclose([dollars,loss,gain],[check.net,check.deep_loss,check.large_win],rtol=0.,atol=1.e-6):raise ValueError("Aggregate row mismatch")
            sums.append(dict(phase=int(ph),family=n,common=len(z),net=float(dollars)))
    write_json(a.work/"secondary_raw_audit.json",dict(status="PASS",all_trades=total,years=rows,aggregate_rows=sums,code=sha256(Path(__file__)),outcome_receipt=sha256(score/"complete.json")))


if __name__=="__main__":main()
