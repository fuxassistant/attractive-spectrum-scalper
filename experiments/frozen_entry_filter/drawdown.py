"""One-unit drawdowns from executable liquidation marks on completely observed account dates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit import MARKET, NS, OUT, DEST, bounds, read_quotes


def excursion(times,bid,ask,trade):
    liq = bid if trade.side==1 else ask
    paid = ask if trade.side==1 else bid
    start,stop = times.searchsorted([trade.entry_ns,trade.hold_exit_ns],side="right")-1
    assert times[0]<=trade.entry_ns<=trade.hold_exit_ns<=times[-1]
    marks=trade.side*(liq[start:stop+1]-paid[start])
    assert marks[-1]==round(trade.cash*NS)
    # Include the flat pre-entry point. The fill at entry immediately pays the observed spread.
    marks=np.r_[np.int64(0),marks]
    decline=(np.maximum.accumulate(marks)-marks).max()
    return tuple(map(int,[marks.min(),marks.max(),decline,marks[-1]]))


def dd(trades):
    equity=0
    peak=0
    worst=0
    for low,high,draw,end in trades:
        worst=max(worst,draw,peak-equity-low)
        peak=max(peak,equity+high)
        equity+=end
    return worst/NS


def run(variant):
    ledger_dir=OUT/"accounts"/variant
    base=pd.read_parquet(OUT/(variant+".parquet"))
    if base.empty:
        return
    data=pd.read_parquet(ledger_dir/"ledger.parquet")
    strict=pd.read_parquet(OUT/"accounts"/(variant+"_strict")/"ledger.parquet",filters=[("policy","==","filter")])
    strict["policy"]="filter_strict"
    ledger=pd.concat([data,strict],ignore_index=True)
    daily=pd.concat([pd.read_csv(ledger_dir/"daily.csv"),
                     pd.read_csv(OUT/"accounts"/(variant+"_strict")/"daily.csv").query("policy=='filter'").assign(policy="filter_strict")])
    complete=daily[daily.unknown==0].groupby("policy").date.agg(set).to_dict()
    common=set.intersection(*complete.values())
    needed=ledger[ledger.apply(lambda row:row.date in complete[row.policy],axis=1)].copy()
    assert needed.entry_known.all() and needed.cash.notna().all()
    ref=needed.drop_duplicates("origin_id").merge(base[["origin_id","utc_date"]],on="origin_id",validate="one_to_one")
    excursions={}
    for (day,utc),frame in ref.groupby(["date","utc_date"]):
        start,stop=bounds(day)
        t,b,a=read_quotes(MARKET/utc,start,stop,["available_ns","bid_nano","ask_nano"])
        for row in frame.itertuples():
            excursions[row.origin_id]=excursion(t,b,a,row)
    rows=[]
    for name,days in complete.items():
        policy=needed.loc[needed.policy.eq(name)].sort_values(["signal_ns","priority"])
        groups=[("policy_complete",sorted(days)),("common_complete",sorted(common))]
        groups.extend(("individual_day",[day]) for day in sorted(days))
        for scope,chosen in groups:
            trades=policy[policy.date.isin(chosen)]
            paths=[excursions[k] for k in trades.origin_id]
            realized=[(min(v,0),max(v,0),max(-v,0),v) for _,_,_,v in paths]
            closed=dd(realized)
            mtm=dd(paths)
            assert mtm>=closed
            if scope=="individual_day":
                known=daily[(daily.policy==name)&(daily.date==chosen[0])].iloc[0]
                assert abs(closed-known.exact_closed_dd)<1e-7
            rows.append(dict(scope=scope,policy=name,dates="|".join(chosen),days=len(chosen),
                             positions=len(paths),cash=round(trades.cash.sum(),6),
                             closed_drawdown=closed,liquidation_drawdown=mtm))
    dest=DEST/(variant+"_drawdown.csv")
    pd.DataFrame(rows).to_csv(dest,index=False)
    print(pd.DataFrame(rows).query("scope=='common_complete'").to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",nargs="?",default="gc_only")
    run(parser.parse_args().variant)
