"""Complete the entry-scale by stop-scale factorial on fixed one-ounce native exposure."""
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.report import account
from .calendar_bounds import calculate
from .evaluate import totals,weeks
from .gc_scale import DEST,contact
from .scaled_eval import data,period


def run():
    root=DEST/"risk_factorial";root.mkdir(exist_ok=True)
    f=pd.read_parquet(DEST/"scores.parquet").query("available_vol>0")
    _,old,slots=data()
    marks=[]
    # Existing units4 meant four *entry* units, which equals the dollar stop for the nominal entry.
    # Here the stop independently uses four measured rolling-volatility units on exactly those entries.
    for day,g in f[f.scale=="dollars"].groupby("day"):
        book=tape(day)
        raw,t,b,a,seg=book;mid=b+a
        for r in g.itertuples():
            i=index_at(raw,t,seg,r.signal);end=t.searchsorted(r.deadline,"left")
            cash,left,how,mae=contact(book,mid,i,end,r.signal,r.deadline,r.side,int(np.rint(r.center*20)),10,4*r.available_vol)
            marks.append(dict(id=r.id,scale=r.scale,policy_stop="vol4",pnl=cash,end=left,outcome=how,mae=mae))
    special=pd.DataFrame(marks)
    special.to_parquet(root/"nominal_entry_vol_stop.parquet",index=False,compression="zstd")
    existing=old[(old.policy_stop=="usd4")|((old.scale=="prior_median_range")&(old.policy_stop=="units4"))].copy()
    existing.loc[existing.policy_stop=="units4","policy_stop"]="vol4"
    outcomes=pd.concat([existing,special],ignore_index=True)
    assert outcomes.set_index(["scale","id","policy_stop"]).index.is_unique
    x=f.merge(outcomes,on=["id","scale"],validate="one_to_many")
    dates=np.array(sorted(slots.day.unique()))
    scores=[];days=[];weekly=[]
    for (era,scale,bank,risk),g in x.groupby(["period","scale","bank","policy_stop"]):
        volcap=risk=="vol4"
        for plan in ("all","wide","strict"):
            q=g[g[plan]]
            for exposure in ("one_oz","risk_budget_max_one_oz"):
                # Size is a per-ounce research equivalent; actual minimum trade size depends on the instrument.
                fraction=np.minimum(1.,1/q.available_vol.to_numpy()) if volcap and exposure!="one_oz" else np.ones(len(q))
                subset=q.assign(pnl=q.pnl*fraction,size=fraction)
                ledger=account(subset)
                d=daily_results(ledger,dates[period(dates)==era]);w=weeks(d)
                tag=dict(period=era,scale=scale,bank=bank,risk=risk,exposure=exposure,plan=plan)
                scores.append(dict(**tag,proposals=len(q),median_stop=4*q.available_vol.median() if volcap else 4.,
                                   median_size=ledger["size"].median(),**totals(d,w,ledger)))
                days.append(d.reset_index().assign(**tag));weekly.append(w.reset_index().assign(**tag))
    pd.DataFrame(scores).to_csv(root/"accounts.csv",index=False)
    pd.concat(days).to_csv(root/"daily.csv",index=False);pd.concat(weekly).to_csv(root/"weekly.csv",index=False)
    calculate(root,["period","scale","bank","risk","exposure","plan"])


if __name__=="__main__":run()
