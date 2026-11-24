"""Independent checks of clocks, native cash, permutation expectation and model economic arithmetic."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from evaluate import auc,matched_random
from ledger import HERE,RESEARCH,RUN,NS


def verify():
    frame=pd.read_parquet(HERE/"ledger.parquet")
    common=frame[frame.common]
    arrays=RUN/"data/arrays.npz"
    check={"all_common_slots":len(common),"paired_random_cases":0}
    for n in (3,4,6):
        ex=frame[frame.follow.notna()].iloc[:n].copy()
        # All keys deliberately coincide while cash values vary.
        for field in ["date","session_bucket","base","side"]:
            ex[field]=ex[field].iat[0]
        actions=np.resize(np.array([1,0,-1]),n)
        expected=matched_random(ex,np.ones(n,dtype=bool),actions).sum()
        cash=[np.where(np.array(a)==1,ex.follow,np.where(np.array(a)==-1,ex.opp,0)).sum() for a in permutations(actions)]
        np.testing.assert_allclose(expected,np.mean(cash),atol=1e-10)
        check["paired_random_cases"]+=len(cash)
    if arrays.exists():
        with np.load(arrays) as arr:
            sample=frame.set_index("origin_id").loc[arr["origin_id"][4003:]]
            for key,name in [("y_break","y_break"),("y_reach","y_reach"),("y_dir","y_follow"),
                             ("cash_follow","follow"),("cash_invert","opp")]:
                y=arr[key][4003:]
                if y.ndim==2:y=y[:,1]
                np.testing.assert_allclose(y,sample[name],equal_nan=True,atol=1e-5)
            forecast=arr["p_break"][4003:]
            known=np.isfinite(forecast)&sample.y_break.notna()
            np.testing.assert_allclose(auc(sample.y_break[known].to_numpy(),forecast[known]),
                                       roc_auc_score(sample.y_break[known],forecast[known]))
            check["array_fields_equal_on_entire_forecast"]=True
    # Verify each side on one actual GC tape per calendar week. Use a source filter,
    # last native order at a timestamp, and the last BBO available at the clock.
    sys.path.insert(0,str(RESEARCH/"gc_renko100_20261123/data"))
    import build as raw
    sources=raw.replay.source_catalog()
    coverage=[]
    for week,g in common[common.follow.notna()].groupby("week",sort=True):
        row=g.iloc[len(g)//2]
        path=Path(sources[row.utc_date][0]["market"])/"quotes.parquet"
        times=[int(row.entry_ns),int(row.exit_ns)]
        quotes=[]
        for at in times:
            q=pq.read_table(path,columns=["available_ns","bid_nano","ask_nano"],
                filters=[("available_ns",">=",at-6*NS),("available_ns","<=",at)]).to_pandas()
            if q.empty:raise ValueError(f"no valid earlier BBO for {row.origin_id}")
            quote=q.iloc[-1]
            quotes.append((quote.bid_nano/NS,quote.ask_nano/NS))
        (eb,ea),(xb,xa)=quotes
        np.testing.assert_allclose([xb-ea,eb-xa],[row.long,row.short],atol=1e-9)
        coverage.append(dict(week=week,origin_id=int(row.origin_id),entry_bid=eb,entry_ask=ea,exit_bid=xb,exit_ask=xa,
                             long=row.long,short=row.short))
    pd.DataFrame(coverage).to_csv(HERE/"native_spot_checks.csv",index=False)
    check["independent_native_long_short_pairs"]=len(coverage)
    check["native_sides"]=len(coverage)*2
    counts=pd.read_csv(HERE/"calendar.csv")
    assert counts.common.sum()==len(common)
    baseline=pd.read_csv(HERE/"baseline_economics.csv")
    b=baseline[(baseline.account=="common")&(baseline.rule=="mechanical")].iloc[0]
    np.testing.assert_allclose(b.net,common.follow.sum(),atol=1e-8)
    np.testing.assert_allclose(b.midpoint_gross-b.spread_cost,b.net,atol=1e-7)
    check["pass"]=True
    (HERE/"verification.json").write_text(json.dumps(check,indent=2),encoding="utf-8")
    print(check)


if __name__=="__main__": verify()
