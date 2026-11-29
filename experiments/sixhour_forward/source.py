"""Causal pre-London contract census and native archive coverage."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from spectrum.features.full_history import DAY, london_ns, mappings, prefix_score, symbol_at
from spectrum.market.source import DbnSource

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_results/sixhour_forward"
MARKETS = ROOT / "research_results/poi_stall_transfer"


def census(row):
    day = row["date"]
    receipt = json.loads((MARKETS / "map" / day / "market_receipt.json").read_text())
    epoch = pd.Timestamp(day, tz="UTC").value
    cutoff = london_ns(epoch // DAY)
    route_map = mappings(receipt)
    score = defaultdict(lambda: [0, 0])
    tail = defaultdict(lambda: (0, 0))
    source = DbnSource(ROOT / receipt["archive"], receipt["member"])
    with ZipFile(source.path) as archive:
        condition = {r["date"]: r["condition"] for r in json.loads(archive.read("condition.json"))}
    for block in source:
        records = block[(block["ts_recv"] >= epoch) & (block["ts_recv"] < cutoff)]
        for inst in np.unique(records["instrument_id"]):
            if inst not in route_map:
                continue
            group = records[records["instrument_id"] == inst]
            route_pairs = np.unique(group["publisher_id"].astype(np.int64) * 256 + group["channel_id"])
            for pair in route_pairs:
                publisher, channel = divmod(int(pair), 256)
                route = (publisher, int(inst), channel)
                side = group[(group["publisher_id"] == publisher) & (group["channel_id"] == channel)]
                count, tail[route] = prefix_score(side, tail[route])
                score[route][0] += count[0]
                score[route][1] += count[1]
    assert source.sha256 == receipt["sha256"] and source.count == receipt["input_count"], day
    choices = sorted((k for k,v in score.items() if v[1]), key=lambda k: (*score[k], -k[1]), reverse=True)
    chosen = choices[0]
    symbol = symbol_at(route_map, chosen[1], epoch // DAY)
    return dict(date=day, symbol=symbol, route=list(chosen), selection_available_ns=cutoff,
                cached_route=receipt["route"], matches_cache=list(chosen) == receipt["route"] and symbol == row["symbol"],
                source_condition=condition.get(day), member=receipt["member"], sha256=source.sha256,
                records=source.count, archive=receipt["archive"],
                prefix_candidates=[dict(route=list(k),symbol=symbol_at(route_map,k[1],epoch//DAY),
                                        trade_volume=score[k][0],complete_records=score[k][1]) for k in choices])


def inventory(path):
    archives = []
    for item in sorted((ROOT / "data/raw").glob("*.zip")):
        with ZipFile(item) as archive:
            pattern=r"-(\d{8})(?:-(\d{8}))?\.mbo\.dbn\.zst$"
            periods=[m.groups() for n in archive.namelist() if (m:=re.search(pattern,n))]
            days=sorted(start for start,end in periods if end is None)
            spans=sorted((start,end) for start,end in periods if end is not None)
            archives.append(dict(archive=item.name,native_daily_members=len(days),native_multi_day_members=len(spans),
                                 first=min((start for start,_ in periods),default=""),
                                 last=max((end or start for start,end in periods),default=""),
                                 post_cut=[d for d in days if d>"20260901"],
                                 post_cut_multi=[(start,end) for start,end in spans if end>"20260901"]))
    (path / "native_inventory.json").write_text(json.dumps(archives,indent=2))


def run():
    path = OUT / "inputs"
    path.mkdir(exist_ok=True, parents=True)
    inventory(path)
    rows = json.loads((MARKETS / "sources.json").read_text())
    with ThreadPoolExecutor(2) as pool:
        census_rows = list(pool.map(census, rows))
    (path / "contract_census.json").write_text(json.dumps(census_rows,indent=2))
    for r in census_rows:
        print(r["date"],r["matches_cache"],r["source_condition"],r["symbol"],len(r["prefix_candidates"]))


if __name__ == "__main__":
    run()
