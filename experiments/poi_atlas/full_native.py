"""Find and replay the nearest 40/40 native weekday block, independent of POI/trade-tape eligibility."""
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_persistence.transfer import Day, campaigns
from experiments.poi_route_risk.prepare import ROOT
from .calendar import PER,SSL,pairs,week
from .later import OUT,RULES


def main():
    meta=json.loads((ROOT/"manifest.json").read_text())
    captures={c["key"]:c for c in meta["captures"]}
    cat=json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    admitted={r["date"]:r for r in cat if r["eligible"]}
    assert len(admitted)==sum(r["eligible"] for r in cat)
    windows=pd.read_csv(OUT/"calendar_candidates.csv")
    best=windows.query("native_eligible_weekdays==40").sort_values("start").iloc[-1]
    assert best.start=="2026-06-01" and best.last_weekday=="2026-07-24"
    receipts=[]
    branches=[]
    for d in pd.bdate_range(best.start,periods=40).strftime("%Y-%m-%d"):
        r=admitted[d]
        src=ROOT/"market"/r["key"]/"quotes.parquet"
        with src.open("rb") as fd:
            digest=hashlib.file_digest(fd,"sha256").hexdigest()
        assert digest==captures[r["key"]]["market_payloads"]["quotes.parquet"]
        fields=["available_ns","bid_nano","ask_nano","bid_size","ask_size","epoch","valid"]
        table=pq.read_table(src,columns=fields,use_threads=False)
        q=np.column_stack([table[col].to_numpy() for col in fields[:-1]])
        valid=table["valid"].to_numpy()&(q[:,1]>0)&(q[:,2]>q[:,1])
        q[~valid,1:5]=0
        assert (np.diff(q[:,0])>=0).all()
        day=campaigns(Day(q),d)
        branches.extend(day)
        receipts.append(dict(day=d,symbol=r["symbol"],capture=r["key"],route=captures[r["key"]]["entry"]["route"],
                             quote_groups=len(q),valid_groups=int(valid.sum()),sha256=digest))
    b=pd.DataFrame(branches)
    b["week"]=week(b.day)
    b.to_parquet(OUT/"native_40d_campaigns.parquet",index=False)
    pd.DataFrame(receipts).to_csv(OUT/"native_40d_sources.csv",index=False)
    raw=[]
    for name,groups in (("week",b.groupby("week")),("day",b.groupby("day")),("all",[("all",b)])):
        for period,g in groups:
            for arm in RULES+["WAIT"]:
                payoff=np.zeros(len(g)) if arm=="WAIT" else g[arm].to_numpy()
                base=g.oneshot.to_numpy()
                known=np.isfinite(payoff)&np.isfinite(base)
                raw.append(dict(period=name,key=period,arm=arm,days=g.day.nunique(),anchors=len(g),
                   touches=g.side.ne(0).sum(),unsupported=g.initial.eq("unsupported_origin").sum(),
                   unknown=np.isnan(payoff).sum(),known_cash=np.nansum(payoff),
                   common_anchors=int(known.sum()),base=base[known].sum(),delta=(payoff[known]-base[known]).sum()))
    pd.DataFrame(raw).to_csv(OUT/"native_40d_results.csv",index=False)
    previous=pd.read_parquet(PER/"account_ledger.parquet")
    previous=previous[previous.date.between(best.start,best.last_weekday)&previous.latency_ms.eq(100)&previous.cohort.eq("all")]
    base=previous[previous.rule.eq("one_shot")][["episode_id","visit_ns","cash","date","complete"]]
    pd.DataFrame(pairs(previous,base,"prior_POI_39_counterpart")).to_csv(OUT/"native_window_prior_poi.csv",index=False)
    ori=pd.read_parquet(SSL/"origins.parquet")
    missing=set(b.day)-set(ori.date)
    assert missing=={"2026-07-03"}


if __name__=="__main__":
    main()
