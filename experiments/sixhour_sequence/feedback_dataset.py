"""Build past-hypothesis tokens on their actual release clock, with an unresolved count."""
import hashlib
import json

import numpy as np
import pandas as pd

from .dataset import LENGTH,NS,OUT,RES


TOKEN_GEOM=["age_after_release","duration","current_day","side_alignment","relative_center","prior_remain",
            "prior_peak","prior_spread","same_kind","same_clock","same_origin"]
REWARDS=["returned","clean2","clean4","clean8","pnl2","pnl4","pnl8","pnl_inf"]
TIERS=["today","yesterday","same_side","near_center"]
COUNTS=["open_today","open_same_side","resolved_today","resolved_yesterday","seen_near_center"]
AGG=["returned","clean4","pnl4","pnl8","pnl_inf"]


def prepare_publications(f):
    h=f[f.n.eq(1)].copy()
    contacts=h[["end2","end4","end8","end_inf"]]
    fast=h.ret.eq(1)&h.kind_inf.eq(1)&contacts.ge(0).all(axis=1)
    h["published"]=np.where(fast,contacts.max(1),h.deadline+100_000_000).astype("int64")
    assert h.published.gt(h.signal).all()
    for cap in [2,4,8]:
        h["clean"+str(cap)]=h["kind"+str(cap)].eq(1).astype(float).where(h["kind"+str(cap)].ge(0)&h.ret.notna())
    h["returned"]=h.ret
    return h


def encode(h,r):
    # Filter known signal times first. Neither membership nor ranking of the
    # released set can depend on an outcome still hidden at r.signal.
    seen=h[h.signal<r.signal]
    eligible=seen[seen.published<r.signal].sort_values(["published","id"],kind="stable")
    pending=seen[seen.published>=r.signal]
    today=eligible.day.eq(r.day)
    near=eligible.center.sub(r.center).abs().le(1.)
    masks=[today,~today,eligible.side.eq(r.side),near]
    snap=list(np.log1p([pending.day.eq(r.day).sum(),pending.side.eq(r.side).sum(),
                        today.sum(),(~today).sum(),near.sum()]))
    for mask in masks:
        kept=eligible[mask]
        snap.append(np.log1p(len(kept)))
        snap.extend(kept[AGG].mean().to_numpy())
    tail=eligible.tail(LENGTH)
    token=np.full((LENGTH,len(TOKEN_GEOM)+len(REWARDS)),np.nan,np.float32)
    if len(tail):
        metadata=np.column_stack([
            np.log1p((r.signal-tail.published)/NS/60),np.log1p((tail.published-tail.signal)/NS/60),
            tail.day.eq(r.day),r.side*tail.side,r.side*(tail.center-r.center),tail.remain,tail.peak,tail.spread,
            tail.kind.eq(r.kind),tail.clock.eq(r.clock),tail.origin.eq(r.origin)])
        token[-len(tail):]=np.column_stack((metadata,tail[REWARDS].to_numpy()))
    return np.asarray(snap,np.float32),token,len(tail),int(tail.published.max()) if len(tail) else -1


def augment_centers(f):
    old=pd.read_parquet(RES/"poi_return_trend/events.parquet",columns=["event_id","center"])
    new=pd.read_parquet(RES/"sixhour_forward/inputs/contact_stream.parquet",columns=["origin","center"]).drop_duplicates()
    mapping=pd.concat([old.rename(columns={"event_id":"origin"}),new],ignore_index=True).drop_duplicates()
    assert not mapping.origin.duplicated().any()
    g=f.merge(mapping,on="origin",validate="many_to_one")
    assert list(g.id)==list(f.id)
    return g


def run():
    f=augment_centers(pd.read_parquet(OUT/"paths.parquet"))
    h=prepare_publications(f)
    summaries=[];tokens=[];counts=[];last=[]
    days=list(f.day.drop_duplicates());prev=None
    sample_rows=[]
    for day in days:
        g=f[f.day.eq(day)]
        if prev is not None and g.symbol.iat[0]==prev[1] and (pd.Timestamp(day)-pd.Timestamp(prev[0])).days<=4:
            available=h[h.day.isin([prev[0],day])]
        else:
            available=h[h.day.eq(day)]
        for r in g.itertuples():
            s,x,n,t=encode(available,r)
            summaries.append(s);tokens.append(x);counts.append(n);last.append(t)
            sample_rows.append(r.id)
        prev=(day,g.symbol.iat[0])
    assert sample_rows==list(f.id)
    assert (np.asarray(last)<f.signal.to_numpy()).all()
    digest=hashlib.sha256("\n".join(sample_rows).encode()).hexdigest()
    np.savez_compressed(OUT/"feedback_stream.npz",summary=np.asarray(summaries),tokens=np.asarray(tokens),
                        count=np.asarray(counts),published=np.asarray(last),ids=digest)
    f[["id","day","split","n"]].assign(history_count=counts,last_publication=last,
               current_pending=np.expm1(np.asarray(summaries)[:,0]).round().astype(int)).to_parquet(OUT/"feedback_coverage.parquet",index=False)
    receipt=dict(ids_sha=digest,rows=len(f),source_first=len(h),tokens=TOKEN_GEOM+REWARDS,counts=COUNTS,tiers=TIERS,
                 aggregate_fields=AGG,all_publications_before_signal=True,strict_date_gap_days=4)
    (OUT/"feedback_schema.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print("built",len(f),sum(np.asarray(counts)>0),flush=True)


if __name__=="__main__":run()
