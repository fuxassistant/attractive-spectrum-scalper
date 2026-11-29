"""Inventory native archive members and verify original spot M1 coverage by UTC date."""
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"data/raw"
OUT=ROOT/"research_results/frozen_entry_filter/coverage"
DEPTH=Path("D:/Depth/m5/data")
CUTOFF="2026-09-10"


def streamed_sha(stream):
    digest=hashlib.sha256()
    for block in iter(lambda:stream.read(2**20),b""):
        digest.update(block)
    return digest.hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=json.loads((DEPTH/"xauusd_m1_full.csv.metadata.json").read_text())
    spot=RAW/"ctrader/OHLC/xauusd_m1_full.csv"
    with spot.open("rb") as f, ZipFile(DEPTH/"ctrader_xauusd_m1.zip") as z, z.open("xauusd_m1_full.csv") as archived:
        sha=streamed_sha(f)
        assert sha==meta["csv_sha256"]==streamed_sha(archived)
    counts={}
    for c in pd.read_csv(spot,usecols=["timestamp_ms"],chunksize=800000):
        ts=pd.to_datetime(c.timestamp_ms,unit="ms",utc=True)
        for day,n in ts.dt.normalize().value_counts().items():
            key=day.strftime("%Y-%m-%d")
            counts[key]=counts.get(key,0)+n
    assert sum(counts.values())==meta["bar_count"]
    archives=[]; new_rows=[]
    for bundle in sorted(RAW.glob("GLBX-*.zip")):
        with ZipFile(bundle) as z:
            condition={entry["date"]:entry["condition"] for entry in json.loads(z.read("condition.json"))}
            docs=json.loads(z.read("manifest.json"))["files"]
            mbo=[m for m in docs if m["filename"].endswith(".mbo.dbn.zst")]
            archives.append(dict(filename=bundle.name,mbo_members=len(mbo),from_condition=min(condition),through_condition=max(condition),
                                 first_member=mbo[0]["filename"],last_member=mbo[-1]["filename"]))
            for m in mbo:
                token=re.fullmatch(r"glbx-mdp3-(\d{8})\.mbo\.dbn\.zst",m["filename"])
                if not token: continue
                day=pd.Timestamp(token[1]).strftime("%Y-%m-%d")
                if day<=CUTOFF: continue
                market=json.loads((ROOT/"research_results/poi_stall_transfer/map"/day/"market_receipt.json").read_text())
                assert market["sha256"]==m["hash"].removeprefix("sha256:") and market["member"]==m["filename"]
                new_rows.append(dict(utc_file_date=day,source_zip=bundle.name,member=m["filename"],
                                     condition=condition[day],member_sha256=market["sha256"],
                                     symbol=market["symbol"],utc_spot_minutes=counts.get(day,0),
                                     spot_archive_continues=day<=max(counts)))
    new_rows.sort(key=lambda r:r["utc_file_date"])
    with (OUT/"new_dates.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(new_rows[0]));writer.writeheader();writer.writerows(new_rows)
    zip_inventory=[]
    for p in sorted(DEPTH.rglob("*.zip")):
        with ZipFile(p) as z:
            relevant=[m for m in z.namelist() if re.search(r"(?i)(?:xauusd.*m1(?:\.|_|$)|m1.*xauusd)",Path(m).name)]
            zip_inventory.append(dict(path=str(p.relative_to(DEPTH)),members=len(z.namelist()),xauusd_m1_members=relevant))
    receipt=dict(spot_feed=meta["source"],host=meta["host"],symbol=meta["symbol_resolved"],symbol_id=meta["symbol_id"],
                 original_first=meta["first_bar_utc"],original_last=meta["last_bar_utc"],last_bar_completed_utc="2026-09-10T14:49:00Z",
                 original_rows=int(sum(counts.values())),original_csv_sha256=sha,
                 spot_copy_and_uncompressed_zip_match=True,native_archives=archives,
                 source_dir_zip_inventory=zip_inventory,new_member_count=len(new_rows),new_spot_minutes=int(sum(r["utc_spot_minutes"] for r in new_rows)))
    (OUT/"source_coverage.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(len(archives),"MBO archives;",len(new_rows),"late files;",len(zip_inventory),"source ZIPs; exact CSV agrees")


if __name__=="__main__":
    main()
