"""A separately defined client-side risk policy liquidates on restored book support."""
import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.report import account
from .calendar_bounds import calculate
from .evaluate import totals,weeks
from .gc_scale import DEST
from .scaled_eval import data,period


@njit
def emergency(book,stamp,deadline,side,center,band,cap,dwell_ns=0):
    raw,t,b,a,seg=book
    i=index_at(raw,t,seg,stamp);entry=index_at(raw,t,seg,stamp+LAT)
    if min(i,entry)<0 or seg[entry]!=seg[i]:
        return np.nan,-1,-1,-1,-1
    paid=(a[entry] if side==1 else b[entry])/10.
    end=np.searchsorted(t,deadline)
    lost=-1;start_recovery=-1;signal=deadline;status=0
    for k in range(i,end):
        if seg[k]!=seg[i]:
            lost=k;start_recovery=k;break
        cash=side*((b[k] if side==1 else a[k])/10.-paid)
        if k>=entry and cash<=-cap+1e-8:
            signal=max(t[k],stamp+LAT);status=2;break
        if abs((b[k]+a[k])/20.-center)<=band+1e-8:
            signal=max(t[k],stamp+LAT);status=1;break
    if lost<0 and status==0 and index_at(raw,t,seg,deadline)<0:
        lost=end;start_recovery=end
    if lost>=0:
        # An earlier quote gap was observable by the time a valid quote returned.
        k=start_recovery
        onset=-1
        while k<len(t):
            if seg[k]<0:onset=-1
            else:
                if onset<0 or seg[onset]!=seg[k]:onset=k
                if t[k]-t[onset]>=dwell_ns:break
            k+=1
        if k>=len(t):return np.nan,-1,-2,-1,-1
        signal=t[k];status=3;expected_seg=seg[k]
        # How long after previous good quote did the observation become valid again?
        prev=min(lost-1,len(t)-1)
        last_good=t[prev] if prev>=0 else stamp
    else:
        expected_seg=seg[i]
        last_good=-1
    at=signal+LAT;x=index_at(raw,t,seg,at)
    if x<entry or seg[x]!=expected_seg:
        return np.nan,-1,-3 if status!=3 else -4,last_good,signal
    return side*((b[x] if side==1 else a[x])/10.-paid),at,status,last_good,signal


def run(dwell_ns=0):
    f=pd.read_parquet(DEST/"scores.parquet").query("bank=='clock' and available_vol>0")
    _,orders,slots=data()
    f=f.merge(orders,on=["id","scale"],validate="one_to_many")
    missing=f[f.pnl.isna()]
    # Replay every unknown under the explicitly different risk rule, irrespective of later portfolio admission.
    fixes=[]
    for day,p in missing.groupby("day"):
        book=tape(day)
        for r in p.itertuples():
            cap=4. if r.policy_stop=="usd4" else 4*r.unit if r.policy_stop=="units4" else np.inf
            cash,end,status,last,resume=emergency(book,r.signal,r.deadline,r.side,r.center,.5*r.unit,cap,dwell_ns)
            assert not np.isfinite(cash) or status==3,(day,r.id,status,cash)
            fixes.append(dict(id=r.id,scale=r.scale,policy_stop=r.policy_stop,result=cash,resettled=end,
                              connection_status=status,last_good=last,resume=resume,day=day,clock=r.clock))
    root=DEST/("reconnect_1s" if dwell_ns else "reconnect");root.mkdir(exist_ok=True)
    residual=pd.DataFrame(fixes)
    residual.to_parquet(root/"individual.parquet",index=False,compression="zstd")
    join=f.merge(residual[["id","scale","policy_stop","result","resettled","connection_status"]],on=["id","scale","policy_stop"],how="left",validate="one_to_one")
    off=join.pnl.isna()
    join.loc[off,"pnl"]=join.loc[off,"result"];join.loc[off,"end"]=join.loc[off,"resettled"]
    rows=[];wks=[];dys=[];ledger_rows=[]
    dates=np.array(sorted(slots.day.unique()))
    for (era,scale,stop),g in join.groupby(["period","scale","policy_stop"]):
        for plan in ("all","wide","strict"):
            selected=g[g[plan]]
            led=account(selected)
            daily=daily_results(led,dates[period(dates)==era]);w=weeks(daily)
            tag=dict(period=era,scale=scale,policy_stop=stop,plan=plan)
            emergency_ledger=led[led.connection_status.eq(3)]
            rows.append(dict(**tag,connection_exits=len(emergency_ledger),connection_cash=emergency_ledger.pnl.sum(),**totals(daily,w,led)))
            wks.append(w.reset_index().assign(**tag));dys.append(daily.reset_index().assign(**tag))
            ledger_rows.append(led[["id","day","signal","pnl","end","connection_status"]].assign(**tag))
    pd.DataFrame(rows).to_csv(root/"accounts.csv",index=False)
    pd.concat(wks).to_csv(root/"weekly.csv",index=False);pd.concat(dys).to_csv(root/"daily.csv",index=False)
    pd.concat(ledger_rows).to_parquet(root/"ledger.parquet",index=False,compression="zstd")
    calculate(root,["period","scale","policy_stop","plan"])


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--require-one-second",action="store_true")
    run(NS if p.parse_args().require_one_second else 0)
