"""Choose one watch at the receiving clock with strictly delayed route feedback."""
import numpy as np
import pandas as pd
from .build import OUT,all_days,week_of

KEY = ["clock","bank","rule","source"]
BASE = KEY[:3]


def decisions(frame):
    f=frame[frame.bank.isin(["clock","leg"])].sort_values(["now","bank","rule"]).copy()
    f["watch_cash"]=f.route_cash.where(f.route_status.ne(0),0.)
    train=f[f.period.eq("train")]
    bg=train.groupby(BASE).watch_cash.agg(["mean","count"])
    local=train.groupby(KEY).watch_cash.agg(["sum","count"])
    traces=[]
    for day,g in f[~f.period.eq("train")].groupby("day"):
        monday=week_of(day)
        old=(pd.Timestamp(monday)-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        recent=f[(f.day>=old)&(f.day<day)&f.watch_cash.notna()]
        snapshot=g.copy()
        parent=bg["mean"].reindex(pd.MultiIndex.from_frame(g[BASE])).fillna(0.).to_numpy()
        counts=local.reindex(pd.MultiIndex.from_frame(g[KEY])).fillna(0.)
        historical=(counts["sum"].to_numpy()+12*parent)/(counts["count"].to_numpy()+12)
        snapshot["frozen"]=historical
        for label,history in (("previous_week",recent[recent.day<monday]),("two_weeks",recent)):
            mem=history.groupby(KEY).agg(cash=("watch_cash","sum"),n=("watch_cash","count"),days=("day","nunique"))
            seen=mem.reindex(pd.MultiIndex.from_frame(g[KEY])).fillna(0.)
            adj=(seen.cash.to_numpy()+5*historical)/(seen.n.to_numpy()+5)
            snapshot[label]=np.where((seen.n>=3)&(seen.days>=2),adj,historical)
        for mode in ("frozen","previous_week","two_weeks"):
            chosen=snapshot.sort_values(["now",mode,"bank","rule"],ascending=[True,False,True,True]).drop_duplicates("now")
            chosen=chosen.loc[chosen[mode]>0].copy()
            chosen["policy"]=mode
            chosen["score"]=chosen[mode]
            traces.append(chosen)
    return pd.concat(traces,ignore_index=True)


def main():
    f=pd.read_parquet(OUT/"two_level_ledger.parquet")
    out=decisions(f)
    out.to_parquet(OUT/"weekly_watch_ledger.parquet",index=False,compression="zstd")
    # Same trade lifecycle as the unfiltered two-level accounts, preserving the primary tables.
    from experiments.landmark_regimes.events import week_interval
    rows=[]
    for (part,mode),g in out.groupby(["period","policy"]):
        dates=[day for day in all_days() if ("train" if day<"2026-07-01" else "july" if day<"2026-08-01" else "test")==part]
        for name in ("route","mirror"):
            cash=g[name+"_cash"];status=g[name+"_status"]
            daily=pd.DataFrame({"day":g.day,"cash":cash,"unknown":status.lt(0)}).groupby("day").sum().reindex(dates,fill_value=0)
            full=daily.loc[daily.unknown==0,"cash"]
            lo,hi=week_interval(full,full.index)
            rows.append(dict(period=part,policy=mode,arm=name,requests=len(g),trades=cash.count(),unknown=status.lt(0).sum(),
                             known=cash.sum(),full_days=len(full),full_net=full.sum(),daily_lo=lo,daily_hi=hi,
                             without_best2=cash.sum()-cash.nlargest(2).sum(),without_two_days=full.sum()-full.nlargest(2).sum()))
    pd.DataFrame(rows).to_csv(OUT/"weekly_watch_accounts.csv",index=False)
    # Later outcomes and same-day outcomes cannot change this day's enrolled watches.
    cutoff="2026-09-09"
    a=f[f.day<=cutoff].copy()
    a.loc[a.day==cutoff,["route_cash","route_status"]]=[999.,1]
    replay=decisions(a)
    cols=["rid","bank","rule","policy","score"]
    pd.testing.assert_frame_equal(out[out.day==cutoff][cols].reset_index(drop=True),replay[replay.day==cutoff][cols].reset_index(drop=True))


if __name__=="__main__":
    main()
