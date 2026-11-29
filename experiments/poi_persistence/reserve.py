"""Freeze a one-lot stop-slippage allowance on April–May before budgeting later retries."""
import json
import numpy as np
import pandas as pd

from experiments.poi_range_ssl.evaluate import marks
from experiments.poi_selfcrit_90.scores import day_interval
from .replay import EPS, OUT


def reserve_quantity(cash,risk,buffer):
    return np.clip(np.floor(((3*risk+cash)+EPS)/((1+buffer)*risk)),0,2).astype(int)


def assemble(one,fixed,double,buffer):
    for ref in (one,double):
        np.testing.assert_array_equal(fixed.episode_id,ref.episode_id)
    out=fixed.copy()
    public=fixed.signal.isin(["reclaim","acceptance"])
    assert out.loc[public,"initial_pnl"].notna().all()
    out["allowed"]=0
    out.loc[public,"allowed"]=reserve_quantity(fixed.loc[public,"initial_pnl"],fixed.loc[public,"risk"],buffer)
    more=public & out.allowed.eq(2)
    for field in ("pnl","exit_ns","qty","entry_ns","reason"):
        out.loc[more,field]=double.loc[more,field]
    wait=public & out.allowed.eq(0)
    out.loc[wait,"pnl"]=one.loc[wait,"pnl"]
    out.loc[wait,"exit_ns"]=fixed.loc[wait,"decision_ns"]
    out.loc[wait,"qty"]=0
    out.loc[wait,"entry_ns"]=-1
    out.loc[wait,"reason"]="reserve_veto"
    out["incremental_pnl"]=out.pnl-out.initial_pnl
    return out


def book(table):
    status,cash=marks(table,table.eligible.to_numpy())
    complete=~table.date.isin(table.loc[status==3,"date"]).to_numpy()
    executed=(status==1)&table.qty.gt(0).to_numpy()
    breach=(status==1)&(table.pnl < -3*table.risk-EPS).to_numpy()
    return dict(cash=cash,complete=complete,status=status,executed=executed,breach=breach)


def stats(q,ledger,keep):
    status=ledger["status"]
    known=status==1
    continued=keep & ledger["executed"]
    breached=keep & ledger["breach"]
    return dict(cash=np.nansum(ledger["cash"][keep]),submitted=np.sum(keep & np.isin(status,[1,3])),
                unknown=np.sum(keep & (status==3)),known_games=np.sum(keep & known),
                continued=np.sum(continued),doubles=np.sum(continued & q.qty.eq(2)),breaches=np.sum(breached),
                breaches_after_continuation=np.sum(continued & breached),
                worst_r=(q.loc[keep & known,"pnl"]/q.loc[keep & known,"risk"]).min())


def main():
    src=pd.read_parquet(OUT/"paths.parquet")
    # Use exactly one policy and one latency per calibration episode. Risk is per added lot.
    cal=src.query("split=='cal' and eligible and rule=='semantic_1' and latency_ms==100 and qty==1 "
                  "and reason=='stop' and initial_reason=='stop' and entry_ns>=0").dropna(subset=["incremental_pnl"])
    assert len(cal)>0 and cal.date.max()<"2026-06-01" and cal.episode_id.is_unique
    slips=np.maximum(0.,-cal.incremental_pnl/cal.risk-1)
    buffer=float(np.quantile(slips,.95))
    setup=dict(calibration="April-May available 100ms semantic_1 additional stops, one observation per episode",
               start=cal.date.min(),end=cal.date.max(),days=cal.date.nunique(),n=len(cal),q=.95,buffer_r=buffer)
    (OUT/"reserve_calibration.json").write_text(json.dumps(setup,indent=2),encoding="utf8")
    observed=pd.read_parquet(OUT/"depth_paths.parquet")
    observed=observed[observed.rule.eq("semantic_2")]
    pairs=[];summary=[];actions=[]
    for lat in (100,250):
        forms={}
        for arm in ("one_shot","semantic_1","semantic_2"):
            d=src[src.split.eq("test") & src.latency_ms.eq(lat) & src.rule.eq(arm)].sort_values("visit_ns").reset_index(drop=True)
            if arm=="semantic_2":
                exact=observed[observed.latency_ms.eq(lat)].sort_values("visit_ns").reset_index(drop=True)
                np.testing.assert_array_equal(exact.episode_id,d.episode_id)
                for field in ("pnl","exit_ns","qty","entry_ns","reason"):
                    d[field]=exact[field]
                d["incremental_pnl"]=d.pnl-d.initial_pnl
            forms[arm]=d
        reserve=assemble(forms["one_shot"],forms["semantic_1"],forms["semantic_2"],buffer)
        forms["reserve"]=reserve
        actions.append(reserve[["date","episode_id","latency_ms","decision_ns","signal","initial_pnl","risk",
                                "allowed","qty","entry_ns","exit_ns","incremental_pnl","pnl","reason"]])
        books={name:book(table) for name,table in forms.items()}
        for name,ledger in books.items():
            q=forms[name]
            for kind,keep in (("all",np.ones(len(q),bool)),("complete",ledger["complete"])):
                summary.append(dict(rule=name,coverage=kind,latency_ms=lat,n=keep.sum(),
                                    days=q.loc[keep,"date"].nunique(),**stats(q,ledger,keep)))
        for name in ("one_shot","semantic_1","semantic_2"):
            a,b=books["reserve"],books[name]
            common=a["complete"] & b["complete"];days=reserve.loc[common,"date"]
            delta=(a["cash"]-b["cash"])[common]
            lo,hi=day_interval(delta,days)
            pairs.append(dict(latency_ms=lat,control=name,days=days.nunique(),onsets=common.sum(),
                    change=delta.sum(),mean=delta.mean(),lo=lo,hi=hi,
                    **{"reserve_"+k:v for k,v in stats(reserve,a,common).items()},
                    **{"control_"+k:v for k,v in stats(forms[name],b,common).items()}))
    pd.DataFrame(summary).to_csv(OUT/"reserve_accounts.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"reserve_paired.csv",index=False)
    pd.concat(actions).to_parquet(OUT/"reserve_paths.parquet",index=False)
    print(setup)


if __name__=="__main__":
    main()
