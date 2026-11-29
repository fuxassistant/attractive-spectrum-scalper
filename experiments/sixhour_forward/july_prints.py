"""Admit the independently recovered native GCQ6 July 3 prints missing from trades_v1."""
import hashlib
import json

import pandas as pd
from experiments.adaptive_poi_route.build import catalog
from experiments.small_take_player.inputs import ARCH
from .source import ROOT,OUT


def run():
    day="2026-07-03"
    source=ROOT/"research_results/poi_atlas/calendar"
    info=json.loads((source/"native_40d_recovered_source.json").read_text())[0]
    old=source/"native_40d_recovered_trades_2026-07-03.parquet"
    selection=catalog()[day]
    assert info["day"]==day and info["symbol"]==selection["symbol"] and info["route"]==selection["route"]
    assert not info["old_trade_file_present"] and info["session_quotes_matched"]==966458
    # The recovery job already compared every trade with action T in the raw month,
    # and checked the compressed DBN digest. Verify that digest against the archive inventory.
    from zipfile import ZipFile
    archive=next((ROOT/"data/raw").glob("GLBX-20260805*.zip"))
    with ZipFile(archive) as z:
        expected={r["filename"]:r["hash"].split(":")[-1] for r in json.loads(z.read("manifest.json"))["files"]}
    assert expected[info["member"]]==info["raw_sha256"]
    f=pd.read_parquet(old,columns=["ts_recv","price","size","side"])
    assert len(f)==info["trades"] and f["size"].sum()==info["volume"] and f.ts_recv.is_monotonic_increasing
    dest=OUT/"inputs/prints"/(day+".parquet")
    f.to_parquet(dest,index=False,compression="zstd")
    with dest.open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
    (dest.parent/"july_recovery.json").write_text(json.dumps(dict(**info,derived_sha=sha,origin=str(old)),indent=2))


if __name__=="__main__":run()
