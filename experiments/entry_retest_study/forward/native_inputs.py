"""Recreate the frozen Renko parent's GC time, trade and finished-bar inputs."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.entry_retest_study.paths import NS, OUT, parent
from experiments.poi_stall_transfer.market import completed_spot_minutes
from experiments.poi_persistence.transfer import rebuild as native_publications
from spectrum.features.full_history import london_ns, mappings, prefix_score
from spectrum.market.calendar import MarketCalendar
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource

PORT=ROOT/"research_results/gc_weekly_sequence_20261124/race/portable"
DEST=OUT/"forward"
MAP=ROOT/"research_results/poi_stall_transfer/map"
SOURCES=json.loads((MAP.parent/"sources.json").read_text())
DATES=[r["date"] for r in SOURCES if r["date"]<="2026-09-10"]
KNOWN="2026-09-01"
MIN=60*NS
DAY=86400*NS


def read_book(day, original=None):
    if original is not None:
        p=Path(original["market"])/"quotes.parquet"
    else:
        p=MAP/day/"quotes.parquet"
    columns=["available_ns","bid_nano","ask_nano","bid_size","ask_size","epoch","valid"]
    tab=pq.read_table(p,columns=columns,use_threads=False)
    return {k:tab[k].to_numpy() for k in columns}


def raw_trade_clock(day, archive, route):
    member="glbx-mdp3-"+day.replace("-","")+".mbo.dbn.zst"
    with ZipFile(archive) as z:
        digest={r["filename"]:r["hash"] for r in json.loads(z.read("manifest.json"))["files"]}[member]
        assert {r["date"]:r["condition"] for r in json.loads(z.read("condition.json"))}[day]=="available"
    outright=mappings(dict(archive=archive,member=member))
    ids=np.array(list(outright))
    lo=pd.Timestamp(day,tz="UTC").value
    selection=london_ns(lo//DAY)
    pending=defaultdict(lambda:(0,0))
    scores=defaultdict(lambda:np.zeros(2,dtype="int64"))
    records, trades=[],[]
    stream=GlbxZipMboSource(archive,member)
    for block in stream:
        mask=(block["ts_recv"]>=lo)&(block["ts_recv"]<lo+DAY)
        r=block[mask & (block["publisher_id"]==route[0])&(block["instrument_id"]==route[1])&(block["channel_id"]==route[2])]
        if len(r):
            records.append(r["ts_recv"].astype("int64"))
            x=r[r["action"]==b"T"]
            if len(x):
                trades.append(pd.DataFrame(dict(ts_recv=x["ts_recv"].astype("int64"),size=x["size"].astype("int64"),
                      price=x["price"].astype("float64")/NS,side=x["side"].view("u1"))))
        prefix=block[mask & (block["ts_recv"]<selection)&np.isin(block["instrument_id"],ids)]
        if len(prefix):
            for inst in np.unique(prefix["instrument_id"]):
                rows=prefix[prefix["instrument_id"]==inst]
                channels=np.unique(np.stack((rows["publisher_id"],rows["channel_id"]),axis=1),axis=0)
                for pub,ch in channels:
                    key=(int(pub),int(inst),int(ch))
                    part=rows[(rows["publisher_id"]==pub)&(rows["channel_id"]==ch)]
                    done,pending[key]=prefix_score(part,pending[key])
                    scores[key]+=done
    assert "sha256:"+stream.compressed_sha256==digest
    winner=max((k for k in scores if scores[k][1]),key=lambda k:(*scores[k],-k[1]))
    if list(winner)!=list(route):
        raise ValueError(f"Pre-London GC contract/route {winner} differs from cached {route} on {day}")
    clocks=np.concatenate(records)
    assert (np.diff(clocks)>=0).all()
    return clocks,pd.concat(trades,ignore_index=True),dict(symbol="GCZ6",selection_available_ns=int(selection),
        route=list(route),sha256=digest,pre_london_volume=int(scores[winner][0]),member=member)


def frozen_clocks(q, raw_t, spot, selector):
    """Original second publication watermark is the first raw route record strictly past the grid."""
    t=q["available_ns"]
    grid=np.arange((t[0]//NS+1)*NS,t[-1],NS,dtype="int64")
    px=t.searchsorted(grid,"right")-1
    idx=raw_t.searchsorted(grid,"right")
    valid=q["valid"][px] & (grid-t[px]<=30*NS)
    published=raw_t[idx]
    local=pd.to_datetime(grid,utc=True)
    ld,ny=local.tz_convert("Europe/London"),local.tz_convert("America/New_York")
    allowed=(valid & (published-grid<=NS) & (grid>=selector) & (ld.hour>=8)&(ld.dayofweek<5)&
             (ny.hour<17)&~MarketCalendar().closed(grid))
    current=np.isin(grid//MIN,spot)
    earlier=np.isin(grid//MIN-1,spot)
    adm=pd.DataFrame(dict(t_ns=grid,available_ns=published,epoch=q["epoch"][px],
                          original_current_minute=allowed & current,entry_allowed=allowed & earlier))
    bars=[]
    for i in np.flatnonzero(grid%MIN==0):
        end=grid[i]; start=end-MIN
        before=t.searchsorted(start,"right")-1; left=max(0,before+1)
        stop=px[i]+1
        times=t[left:stop]
        points=np.r_[max(start,t[0]),times,end]
        positions=np.r_[max(0,before),np.arange(left,stop)]
        span=np.maximum(0,np.minimum(points[1:],t[positions]+30*NS)-points[:-1])
        cover=(span*q["valid"][positions]).sum()/MIN
        active=q["valid"][positions].copy()
        active[0] &= before>=0 and start-t[positions[0]]<=30*NS
        good=positions[active]
        prices=(q["bid_nano"][good]+q["ask_nano"][good])/(2*NS)
        o,h,l,c=(prices[0],prices.max(),prices.min(),prices[-1]) if len(prices) else (np.nan,)*4
        consistent=(q["epoch"][positions].min()==q["epoch"][positions].max() and (len(times)==0 or
                    (np.diff(t[positions])<=30*NS).all()) and q["valid"][positions].all())
        bars.append((published[i],end,q["epoch"][px[i]],bool(consistent and cover>=.95),cover,o,h,l,c))
    return adm,pd.DataFrame(bars,columns=["available_ns","t_ns","epoch","valid","coverage","o","h","l","c"])


def prepare(day,spot,catalog):
    folder=DEST/"native"/day
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists() and json.loads((folder/"receipt.json").read_text()).get("all_publications"):
        return
    if day==KNOWN:
        old=catalog[day][0]
        archive=next((ROOT/"data/raw").glob("*AHVT*.zip"))
        route=old["entry"]["route"]
        q=read_book(day,old)
    else:
        old=None
        manifest=json.loads((MAP/day/"market_receipt.json").read_text())
        route=manifest["route"]; archive=ROOT/manifest["archive"]
        # The old replay map collapses same-nanosecond publications. Parent minute
        # extremes were compiled before that collapse: reconstruct every F_LAST.
        allq,qproof=native_publications(archive,day)
        assert qproof["sha256"]==manifest["sha256"] and qproof["resets"]==1
        t,bid,ask,bq,aq,source_epoch=allq.T
        valid=(bid>0)&(ask>bid)&(bq>0)&(aq>0)
        # The original epoch ID contains an arbitrary capture prefix. Only its
        # constancy across lookback windows can enter a model feature.
        breaks=np.r_[True,(np.diff(t)>30*NS)|(np.diff(source_epoch)!=0)|(valid[1:]!=valid[:-1])]
        epoch=(pd.Timestamp(day).value//DAY)*1_000_000+np.cumsum(breaks)
        q=dict(available_ns=t,bid_nano=bid,ask_nano=ask,bid_size=bq,ask_size=aq,epoch=epoch,valid=valid)
    raw,prints,receipt=raw_trade_clock(day,archive,route)
    adm,bars=frozen_clocks(q,raw,spot,receipt["selection_available_ns"])
    if old:
        ref=pd.read_parquet(Path(old["features"])/"features.parquet",columns=["t_ns","available_ns","epoch","entry_allowed"])
        validate=ref.merge(adm,on="t_ns",suffixes=("_ref","_new"),validate="one_to_one")
        tradable=validate.entry_allowed_ref | validate.original_current_minute
        for feature in ["available_ns","epoch"]:
            assert (validate.loc[tradable,feature+"_ref"]==validate.loc[tradable,feature+"_new"]).all()
        assert (validate.entry_allowed_ref==validate.original_current_minute).all()
        refbars=pd.read_parquet(Path(old["market"])/"bars.parquet")
        z=bars.merge(refbars,on="t_ns",suffixes=("_new","_ref"))
        relevant=z.valid_ref & (z.coverage_ref>=.98)
        for c in ["o","h","l","c","coverage","available_ns","valid"]:
            np.testing.assert_allclose(z.loc[relevant,c+"_new"],z.loc[relevant,c+"_ref"],rtol=0,atol=1e-7)
        receipt["verified_archived_admission_seconds"]=len(validate)
        receipt["verified_archived_bars"]=int(relevant.sum())
    # Final publication per receive time for decision paths and Renko. Keep both edges and price changes.
    unique=np.r_[np.diff(q["available_ns"])!=0,True]
    q={k:v[unique] for k,v in q.items()}
    parts=[]
    for a,b in parent.historical.archive.runs(q):
        bid=q["bid_nano"][a:b];ask=q["ask_nano"][a:b]
        keep=np.r_[True,(np.diff(bid)!=0)|(np.diff(ask)!=0)];keep[-1]=True
        parts.append(pd.DataFrame(dict(available_ns=q["available_ns"][a:b][keep],bid_nano=bid[keep],
            ask_nano=ask[keep],epoch=q["epoch"][a:b][keep],segment_start=q["available_ns"][a])))
    pd.concat(parts,ignore_index=True).to_parquet(folder/"quotes.parquet",index=False)
    prints.to_parquet(folder/"trades.parquet",index=False)
    adm.to_parquet(folder/"admission.parquet",index=False)
    bars.to_parquet(folder/"bars.parquet",index=False)
    receipt["safe_entry_seconds"]=int(adm.entry_allowed.sum())
    receipt["all_publications"]=True
    receipt["current_previous_different"]=int((adm.entry_allowed!=adm.original_current_minute).sum())
    (folder/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(day,receipt,flush=True)


if __name__=="__main__":
    spot=completed_spot_minutes()
    catalog=parent.historical.archive.replay.source_catalog()
    for day in sys.argv[1:] or [KNOWN,*DATES]:
        prepare(day,spot,catalog)
