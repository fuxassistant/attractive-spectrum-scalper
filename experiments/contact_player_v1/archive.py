"""Construct independently validated single-capture GC seconds from selected raw DBN prints.

Route, ordinal span and the reconstructed end ordinal of each complete publication come
from full_mbo_v1. Preserve per-day epochs and admission; every day warms up from scratch.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from spectrum.market.source import DbnSource
from spectrum.market.ingest import PACKED
from spectrum.features.pipeline import compute
from spectrum.representation.representation import ledger_releases,scheduled_open
from experiments.landmark_rules_v1 import context

ROOT=Path("data/derived/full_mbo_v1")
OUT=Path("research_results/contact_player_v1/archives")
NS=10**9
INVALID_FLAGS=4|8|32
DATES={"earlier":[d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03","2026-08-19")],
       "forward":["2026-08-31","2026-09-01"]}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def materialize(date,cap,member,group):
    ent=cap["entry"]
    route=ent["route"]
    target=OUT/group/date
    target.mkdir(parents=True,exist_ok=True)
    if (target/"receipt.json").exists():
        old=json.loads((target/"receipt.json").read_text())
        if old["partition_sha"]==ent["sha256"] and all(sha(target/k)==v for k,v in old["output_sha"].items()):
            return old
        raise ValueError(f"Stale output {target}")
    market=Path(cap["market"])
    seconds=pd.read_parquet(market/"seconds.parquet")
    q=pd.read_parquet(market/"quotes.parquet",columns=["source_ordinal","available_ns","valid","epoch","t_ns"])
    qord=q.source_ordinal.to_numpy()
    assert (np.diff(qord)>0).all()
    release=ledger_releases(seconds,q)
    src=DbnSource(member["archive"],member["member"],block_records=131072)
    digest=hashlib.sha256()
    tally=offset=0
    flagged=np.zeros(len(q),bool)
    batch=[]
    for block in src:
        ids=np.flatnonzero((block["publisher_id"]==route[0])&(block["instrument_id"]==route[1])&(block["channel_id"]==route[2]))
        ids=ids[(ids+offset>=ent["first_ordinal"])&(ids+offset<=ent["last_ordinal"])]
        a=block[ids]
        packed=np.empty(len(a),PACKED)
        packed["record"]=a
        ords=ids+offset
        packed["source_ordinal"]=ords
        digest.update(packed.tobytes())
        tally+=len(ids)
        offset+=len(block)
        flagged_records=(a["flags"]&INVALID_FLAGS!=0)|(a["action"]==b"R")
        if flagged_records.any():
            flagged[np.searchsorted(qord,ords[flagged_records])]=True
        take=(a["action"]==b"T")&(a["size"]>0)&(a["flags"]&32==0)
        if take.any():
            tx=a[take]
            qi=np.searchsorted(qord,ords[take])
            assert (q.t_ns.to_numpy()[qi]>=tx["ts_recv"]).all()
            batch.append(pd.DataFrame(dict(qi=qi,price=tx["price"],qty=tx["size"],side=tx["side"])))
    assert src.sha256==member["sha256"] and digest.hexdigest()==ent["sha256"] and tally==ent["records"]
    tr=pd.concat(batch,ignore_index=True)
    qi=tr.qi.to_numpy()
    tr["available"]=q.available_ns.to_numpy()[qi]
    tr["bucket"]=(q.t_ns.to_numpy()[qi]//NS+1)*NS
    tr["epoch"]=q.epoch.to_numpy()[qi]
    tr["ok"]=q.valid.to_numpy()[qi] & ~flagged[qi]
    for code,side in [("buy",b"B"),("sell",b"A")]:
        tr[code]=np.where(tr.side==side,tr.qty,0)
    g=tr.groupby("bucket",sort=False)
    ref=g.price.transform("first")
    diff=(tr.price-ref)/NS
    tr["s1"]=diff*tr.qty
    tr["s2"]=diff**2*tr.qty
    b=g.agg(qty=("qty","sum"),n=("qty","size"),buy=("buy","sum"),sell=("sell","sum"),
            ref=("price","first"),s1=("s1","sum"),s2=("s2","sum"),lo=("epoch","min"),hi=("epoch","max"),
            ok=("ok","all"),available=("available","max")).reindex(seconds.t_ns,fill_value=0)
    vol=b.qty.to_numpy()
    avg=np.divide(b.s1.to_numpy(),vol,out=np.zeros(len(b)),where=vol>0)
    seconds["trade_volume"]=vol
    seconds["trade_price_mean"]=b.ref.to_numpy()/NS+avg
    seconds["trade_price_m2"]=(b.s2.to_numpy()-vol*avg**2).clip(0)
    matched=np.ones(len(b),bool)
    for field,real in [("count",b.n),("buy",b.buy),("sell",b.sell),("unknown",b.qty-b.buy-b.sell)]:
        matched &= seconds["c_trade_"+field].diff().to_numpy()==real.to_numpy()
    edges=seconds.epoch.eq(seconds.epoch.shift()) & seconds.t_ns.diff().eq(NS) & seconds.valid & seconds.valid.shift(fill_value=False)
    epochs=(b.lo.to_numpy()==seconds.epoch.to_numpy())&(b.hi.to_numpy()==seconds.epoch.to_numpy())
    seconds["trade_moments_valid"]=matched & (release<np.iinfo("int64").max) & ((vol==0)|(epochs&b.ok.to_numpy(dtype=bool)))
    seconds["trade_moments_available_ns"]=np.maximum(release,b.available.to_numpy())
    seconds["available_ns"]=np.maximum.accumulate(np.maximum(seconds.available_ns,seconds.trade_moments_available_ns))
    fm=pd.read_parquet(Path(cap["features"])/"features.parquet",columns=["t_ns","entry_allowed","reference_observed_open"])
    assert np.array_equal(fm.t_ns,seconds.t_ns)
    seconds["reference_observed_open"]=fm.reference_observed_open
    c=compute(seconds,("motion","flow","spectral","spectral_activity","volatility_vwap_exact"))
    cols=list(dict.fromkeys(context.MOTION+context.VWAP+context.FLOW+context.FFT+context.WALL_COLUMNS))
    data={k:seconds[k] for k in ("t_ns","available_ns","epoch")}
    data["admissible"]=c.admitted&fm.entry_allowed
    for k in cols:
        data[k]=c.values[k];data[k+"__known"]=c.masks[k]
    feat=pd.DataFrame(data)
    fast=seconds[["t_ns","epoch","bid","ask","mid","available_ns","valid","book_valid"]].copy()
    fast["decision_open"]=scheduled_open(seconds.t_ns)
    fast["fresh_2s"]=seconds.valid&seconds.book_valid&scheduled_open(seconds.t_ns-1)&(seconds.age_ns<=2*NS)
    # Independently sum individual trade prices and sizes for several actual published windows.
    known=np.flatnonzero(feat.admissible&feat["vwap_exact_900s_center__known"]&(feat.available_ns<feat.t_ns+NS))
    assert len(known)>0
    qa=0
    for i in known[np.linspace(0,len(known)-1,3).astype(int)]:
        end=feat.t_ns.iat[i]
        for w in (60,300,900):
            h=tr[(tr.bucket>end-w*NS)&(tr.bucket<=end)]
            mu=np.average(h.price/NS,weights=h.qty)
            sigma=np.sqrt(np.average((h.price/NS-mu)**2,weights=h.qty))
            assert h.ok.all() and h.available.max()<=feat.available_ns.iat[i]
            np.testing.assert_allclose(feat[f"vwap_exact_{w}s_sigma_ticks"].iat[i],sigma/.1,atol=1e-5)
            if w in (300,900): np.testing.assert_allclose(feat[f"vwap_exact_{w}s_center"].iat[i],mu,rtol=0,atol=1e-7)
            qa+=1
    outputs={}
    for name,frame in [("features.parquet",feat),("fast.parquet",fast)]:
        f=target/name;frame.to_parquet(f,compression="zstd",index=False);outputs[name]=sha(f)
    rec=dict(date=date,symbol=ent["selection"]["symbol"],route=route,group=group,key=cap["key"],member=member["member"],
        member_sha=src.sha256,partition_sha=digest.hexdigest(),market_manifest_sha=cap["market_manifest_sha256"],
        source_hashes={n:sha(market/n) for n in ["seconds.parquet","quotes.parquet"]},base_features_sha=cap["feature_sha256"],
        t_prints=len(tr),direct_windows=qa,compared_seconds=int(edges.sum()),mismatch=int((edges&~matched).sum()),
        admissible_900s_with_known_publish=len(known),output_sha=outputs)
    (target/"receipt.json").write_text(json.dumps(rec,indent=2))
    return rec

def run(group):
    OUT.mkdir(exist_ok=True,parents=True)
    caps={x["entry"]["selection"]["date"]:x for x in json.loads((ROOT/"manifest.json").read_text())["captures"] if x["status"]=="COMPLETE" and x.get("training",{}).get("eligible")}
    members={x["key"]:x for x in json.loads((ROOT/"run_config.json").read_text())["members"]}
    recs=[]
    for date in DATES[group]:
        if date not in caps: continue
        item=caps[date]
        rec=materialize(date,item,members[item["entry"]["member_key"]],group)
        recs.append(rec)
        print(date,rec["symbol"],rec["t_prints"],rec["direct_windows"],flush=True)
    if {r["date"] for r in recs}!=set(DATES[group]):
        raise ValueError("Group missed a requested calendar date")
    for r in recs:
        cap=caps[r["date"]]
        assert sha(Path(cap["market"])/"manifest.json")==cap["market_manifest_sha256"]
        assert sha(Path(cap["features"])/"features.parquet")==cap["feature_sha256"]
        assert all(v==cap["market_payloads"][k] for k,v in r["source_hashes"].items())
    (OUT/group/"receipt.json").write_text(json.dumps(recs,indent=2))

if __name__=="__main__":
    cmd=ArgumentParser();cmd.add_argument("group",choices=list(DATES))
    run(cmd.parse_args().group)


