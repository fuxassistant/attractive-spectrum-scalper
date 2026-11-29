"""Verify matured queue results after deleting every event beyond the qualifying publication."""
import json
import numpy as np
import pandas as pd
from spectrum.market import queue
from experiments.landmark_level_routes.paths import LAT
from .dataset import OUT


def run():
    root=OUT/"range_fifo_days"
    source=json.loads((OUT/"poi_range_fifo_september_sources.json").read_text(encoding="utf8"))
    src={r["day"]:r for r in source["source_files"]}
    days=["2026-09-03","2026-09-23"]
    result=[]
    for day in days:
        rec=src[day]
        fields=["key","first_ordinal","last_ordinal","route","records"]
        items=queue.capture_tapes(rec["archive"],rec["member"],[{k:rec[k] for k in fields}],block_records=262144)
        key,feed=next(iter(items))
        assert key==rec["key"]
        final=np.flatnonzero((feed["flags"]&128)!=0)
        stamps=feed["ts"][final]
        grouped=dict(feed);grouped["ts"]=np.repeat(stamps,np.diff(np.r_[-1,final]))
        legs=pd.read_parquet(root/(day+"_legs.parquet"))
        proofs=["expired",*(value for code,value in queue.KIND.items() if code>0)]
        usable=legs[legs.proof.isin(proofs)&legs.status.ge(0)]
        for _,g in usable.groupby("proof"):
            for r in g.sample(min(3,len(g)),random_state=71304).itertuples():
                cut=int(r.fill) if r.status==1 else int(stamps[stamps.searchsorted(r.ack-1,"right")])
                end=grouped["ts"].searchsorted(cut,"right")
                suffix_deleted={k:v[:end] for k,v in grouped.items()}
                assert suffix_deleted["ts"][-1]==cut
                place=np.array([r.arrival+1],np.int64);side=np.array([r.side],np.int64)
                price=np.array([round(r.limit*10)*LAT],np.int64);expiry=np.array([r.ack-1],np.int64)
                state,when,kind,ahead=queue.probe(suffix_deleted,place,side,price,expiry)
                if r.status==1:
                    assert state[0]==queue.FILLED and when[0]==r.fill and queue.KIND[kind[0]]==r.proof
                    queue.check_fill_proofs(suffix_deleted,place,side,price,state,when)
                else:assert state[0]==queue.EXPIRED
                assert ahead[0]==r.ahead and queue.probe.violations[0]==r.viol
                result.append(dict(day=day,id=r.id,horizon=r.horizon,side=r.side,proof=r.proof,
                                   prefix_last_ns=cut,removed=len(grouped["ts"])-end))
    pd.DataFrame(result).to_csv(OUT/"poi_range_fifo_prefix_cases.csv",index=False)
    (OUT/"poi_range_fifo_prefix_verification.json").write_text(json.dumps(dict(
        dates=days,reproduced=len(result),proofs=sorted({r["proof"] for r in result}),
        minimum_removed_records=int(min(r["removed"] for r in result)))),encoding="utf8")


if __name__=="__main__":run()
