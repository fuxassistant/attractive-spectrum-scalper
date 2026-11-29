"""Literal midpoint, directional crossing, executable edge and native printed return."""
import hashlib
import json

import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.report import account
from .evaluate import weeks,totals
from .gc_scale import DEST
from .scaled_eval import data,period
from .source import ROOT,OUT

LABELS=("literal","mid_through","executable_through","observed_print")


@njit
def print_target(times,prices,start,deadline,level,band):
    for j in range(np.searchsorted(times,start,"left"),np.searchsorted(times,deadline,"left")):
        if abs(prices[j]-level)<=band+1e-8:return times[j]
    return -1


@njit
def marks(book,stamp,deadline,side,level,band,cap,printed):
    raw,t,b,a,seg=book
    i=index_at(raw,t,seg,stamp);j=index_at(raw,t,seg,stamp+LAT)
    cash=np.full(4,np.nan);end_ns=np.full(4,-1,np.int64);status=np.full(4,-1,np.int64)
    if min(i,j)<0 or seg[i]!=seg[j]:return cash,end_ns,status
    fill=stamp+LAT
    paid=(a[j] if side==1 else b[j])/10.
    triggers=np.full(4,deadline,np.int64)
    goal=level-side*band
    pending=np.ones(4,np.bool_)
    status[:]=0
    for k in range(i,np.searchsorted(t,deadline,"left")):
        # Prints with an earlier timestamp precede the next retained quote. A reset intervening
        # between the print and the delayed fill will still fail the final segment check.
        if pending[3] and printed>=0 and printed<t[k]:
            pidx=index_at(raw,t,seg,printed)
            if pidx>=0 and seg[pidx]==seg[j]:
                pending[3]=False;triggers[3]=max(printed,fill);status[3]=1
        if seg[k]!=seg[j]:
            for arm in range(4):
                if pending[arm]:pending[arm]=False;status[arm]=-1
            break
        liquidation=(b[k] if side==1 else a[k])/10.
        middle=(b[k]+a[k])/20.
        at=max(t[k],stamp)
        adverse=k>=j and side*(liquidation-paid)<=-cap+1e-8
        take=(abs(middle-level)<=band+1e-8,side*(middle-goal)>=-1e-8,
              side*(liquidation-goal)>=-1e-8,printed>=0 and printed==t[k])
        for arm in range(4):
            if pending[arm] and (adverse or take[arm]):
                pending[arm]=False;triggers[arm]=max(at,fill);status[arm]=2 if adverse else 1
        if not pending.any():break
    if pending[3] and printed>=0:
        k=index_at(raw,t,seg,printed)
        if k>=0 and seg[k]==seg[j]:
            triggers[3]=max(printed,fill);status[3]=1
    for arm in range(4):
        if status[arm]<0:continue
        ex=index_at(raw,t,seg,triggers[arm]+LAT)
        if ex<j or seg[ex]!=seg[j]:status[arm]=-1;continue
        cash[arm]=side*((b[ex] if side==1 else a[ex])/10.-paid)
        end_ns[arm]=triggers[arm]+LAT
    return cash,end_ns,status


def run():
    root=DEST/"target_meaning";root.mkdir(exist_ok=True)
    f=pd.read_parquet(DEST/"scores.parquet").query("bank=='clock' and available_vol>0").copy()
    _,old,slots=data()
    dates=np.array(sorted(slots.day.unique()))
    old=old[old.policy_stop.isin(["clock","units4"])]
    prior={x["date"]:x for x in json.loads((ROOT/"data/derived/trades_v1/trades_manifest.json").read_text())["days"]}
    scanned=[];rows=[]
    for day,g in f.groupby("day"):
        book=tape(day)
        if day in prior:
            assert prior[day]["symbol"]==g.symbol.iat[0]
            path=ROOT/"data/derived/trades_v1"/(day+".parquet")
            with path.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==prior[day]["file"]["sha256"]
        else:path=OUT/"inputs/prints"/(day+".parquet")
        p=pd.read_parquet(path,columns=["ts_recv","price"])
        pt=p.ts_recv.to_numpy();px=p.price.to_numpy()
        assert np.all(np.diff(pt)>=0)
        for r in g.itertuples():
            printed=print_target(pt,px,r.signal,r.deadline,r.center,.5*r.unit)
            scanned.append(dict(id=r.id,scale=r.scale,day=day,printed=printed,quote_return=r.returns))
            for cap,stop in ((np.inf,"clock"),(4*r.unit,"units4")):
                cash,times,status=marks(book,r.signal,r.deadline,r.side,r.center,.5*r.unit,cap,printed)
                for j,name in enumerate(LABELS):
                    rows.append(dict(id=r.id,scale=r.scale,policy_stop=stop,trigger=name,pnl=cash[j],end=times[j],status=status[j]))
    all_orders=pd.DataFrame(rows)
    # Exact check of unchanged reference arm, including all uncertain fills and end clocks.
    index=["id","scale","policy_stop"]
    nominal=all_orders[all_orders.trigger=="literal"].set_index(index).sort_index()
    check=old.set_index(index).loc[nominal.index]
    for x,y in [("pnl","pnl"),("end","end"),("status","outcome")]:
        np.testing.assert_allclose(nominal[x],check[y],atol=1e-8,rtol=0,equal_nan=True)
    all_orders.to_parquet(root/"orders.parquet",index=False,compression="zstd")
    pd.DataFrame(scanned).to_parquet(root/"print_existence.parquet",index=False,compression="zstd")
    x=f.merge(all_orders,on=["id","scale"],validate="one_to_many")
    summary=[];monthly=[];daysrows=[]
    for (era,scale,stop,signal),g in x.groupby(["period","scale","policy_stop","trigger"]):
        for plan in ("all","wide","strict"):
            p=g[g[plan]];ledger=account(p)
            d=daily_results(ledger,dates[period(dates)==era]);w=weeks(d)
            tag=dict(period=era,scale=scale,policy_stop=stop,trigger=signal,plan=plan)
            summary.append(dict(**tag,reached_before_risk=ledger.status.eq(1).sum(),hit_filled=ledger.pnl[ledger.status==1].sum(),
                                **totals(d,w,ledger)))
            monthly.append(w.reset_index().assign(**tag));daysrows.append(d.reset_index().assign(**tag))
    pd.DataFrame(summary).to_csv(root/"accounts.csv",index=False)
    pd.concat(monthly).to_csv(root/"weekly.csv",index=False);pd.concat(daysrows).to_csv(root/"daily.csv",index=False)


if __name__=="__main__":run()
