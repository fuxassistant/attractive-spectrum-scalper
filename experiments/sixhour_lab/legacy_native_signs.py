"""Separate entries/exits from direction on identical native GC campaigns and calendars."""
import argparse
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run as native
from .legacy_playbook import make_cases,SPLITS


def summarize_matrix(money,day_ids,week_ids):
    daily=np.zeros((len(money),day_ids.max()+1))
    for i in range(day_ids.max()+1):
        daily[:,i]=money[:,day_ids==i].sum(1)
    weekly=np.zeros((len(money),week_ids.max()+1))
    for i in range(week_ids.max()+1):
        weekly[:,i]=daily[:,week_ids==i].sum(1)
    return {"total":daily.sum(1),"day_median":np.median(daily,axis=1),"green_days":(daily>0).sum(1),
            "week_median":np.median(weekly,axis=1),"green_weeks":(weekly>0).sum(1),
            "worst_day":daily.min(1),"without_best3":daily.sum(1)-np.sort(daily,axis=1)[:,-3:].sum(1)}


def audit(key):
    folder=DEST/key
    f=pd.read_parquet(folder/"playbook_cases.parquet")
    d=pd.read_csv(folder/"native_management_days.csv",parse_dates=["day"]).query("arm=='fixed_0225'").set_index("day")
    base=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    base=pd.DatetimeIndex(base.loc[base.model=="enriched_adaptive","day"].unique()).sort_values()
    rows=[]
    for split,left,right in (("all","2025-10-01","2026-09-10"),*SPLITS):
        expected=base[(base>=left)&(base<=right)]
        cash=d.net.reindex(expected)
        complete=cash.notna().groupby(expected.to_period("W")).all()
        valid=expected[expected.to_period("W").isin(complete.index[complete])]
        if not len(valid):
            continue
        g=f[pd.to_datetime(f.day).isin(valid)].reset_index(drop=True)
        assert g.parent.notna().all()
        if not len(g):
            continue
        days=valid.searchsorted(pd.to_datetime(g.day))
        week_ids=pd.factorize(valid.to_period("W"),sort=True)[0]
        # Include zero-opportunity days and weeks in the same complete calendar.
        def stats(m):
            if days.max()<len(valid)-1:
                m=np.column_stack([m,np.zeros(len(m))])
                daily=np.r_[days,len(valid)-1]
            else:
                daily=days
            return summarize_matrix(m,daily,week_ids)
        p=g.parent.to_numpy()
        n=g.opposite.to_numpy()
        side=g.direction.to_numpy()
        long=np.where(side==1,p,n)
        short=np.where(side==-1,p,n)
        assert abs(cash.loc[valid].sum()-p.sum())<1e-5
        actual=stats(p[None,:])
        candidates={"parent":p,"same_clocks_long":long,"same_clocks_short":short,"same_clocks_opposite":n}
        outside=g.day_scenario.isin(["extend","reenter"]).to_numpy()
        outward=np.where(g.day_scenario=="extend",p,n)
        candidates.update(outward_only=np.where(outside,outward,0),outward_inside_parent=np.where(outside,outward,p),
                          parent_extend_only=np.where(g.day_scenario=="extend",p,0))
        for name,x in candidates.items():
            stat=stats(x[None,:])
            for metric,z in stat.items():
                rows.append(dict(split=split,method=name,metric=metric,actual=z[0],calendar_days=len(expected),
                    known_days=len(valid),weeks=len(complete),known_weeks=int(complete.sum()),episodes=len(g),
                    trades=int((g.day_scenario=="extend").sum()) if name=="parent_extend_only" else
                    (int(outside.sum()) if name=="outward_only" else len(g))))
        g["week"]=pd.to_datetime(g.day).dt.to_period("W")
        g["location"]=np.where(outside,"outside","inside_or_unknown")
        rng=np.random.default_rng(44083)
        for label,fields in (("phase_week",["week","phase"]),("phase_week_location",["week","phase","location"])):
            groups=g.groupby(fields,sort=True).indices
            reps=1999
            perm=np.tile(side,(reps,1))
            movable=0
            for ids in groups.values():
                if np.unique(side[ids]).size<2:
                    continue
                orders=rng.random((reps,len(ids))).argsort(axis=1)
                perm[:,ids]=side[ids][orders]
                movable+=len(ids)
            null=stats(np.where(perm==1,long[None,:],short[None,:]))
            for metric,v in null.items():
                point=actual[metric][0]
                rows.append(dict(split=split,method="shuffle_"+label,metric=metric,actual=point,
                    calendar_days=len(expected),known_days=len(valid),weeks=len(complete),known_weeks=int(complete.sum()),
                    episodes=len(g),trades=len(g),movable=movable,null_median=np.median(v),
                    null_025=np.quantile(v,.025),null_975=np.quantile(v,.975),
                    p_greater_or_equal=(1+(v>=point-1e-7).sum())/(1+reps)))
    pd.DataFrame(rows).to_csv(folder/"native_sign_controls.csv",index=False)
    print(key,"native sign controls",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--keys",nargs="+",default=["seed31_oneway0.225","correctday_seed31_oneway0.225",
                        "delayedfeed_seed31_oneway0.225","seed73_oneway0.225"])
    parser.add_argument("--until",required=True)
    args=parser.parse_args()
    due=datetime.fromisoformat(args.until)
    for key in args.keys:
        while not (RESULT/key/"metrics.csv").is_file() and datetime.now(timezone.utc)<due:
            time.sleep(30)
        if datetime.now(timezone.utc)>=due:
            break
        native(31,.225,due,tag="native_management",flat_first=True,source_key=key,
               account_mode="daily_clock",trace_arm="fixed_0225")
        make_cases(DEST/key)
        audit(key)
