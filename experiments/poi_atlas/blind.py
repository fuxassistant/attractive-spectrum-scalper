"""Decision-time visual review tied to the extremal and representative tree gradients."""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.poi_persistence import charts
from experiments.poi_range_ssl.data import OUT as BASE
from experiments.poi_route_risk.prepare import CACHE

OUT=Path("research_results/poi_atlas")


def selected():
    picks=pd.read_csv(OUT/"trees/cases.csv")
    picks=picks[(picks["head"].eq("repeat") & picks.case.isin(["Минимум","Максимум"]))|
                (picks["head"].eq("reverse") & picks.case.isin(["Медиана","Случай"]))]
    picks=picks.assign(rule=picks["head"].map({"repeat":"signal_same_1","reverse":"signal_flip_1"}))
    paths=pd.read_parquet(charts.OUT/"paths.parquet",filters=[("latency_ms","==",100)])
    cases=picks.merge(paths,on=["episode_id","rule"],suffixes=("_gradient",""),validate="one_to_one")
    original=pd.read_parquet(BASE/"fills.parquet",filters=[("latency_ms","==",100)],
        columns=["episode_id","seg","exit_px","exit_ns","status","support_end_ns"])
    original=original.rename(columns={"exit_px":"original_exit_px","exit_ns":"original_exit_ns","status":"original_status"})
    centers=pd.read_parquet(BASE/"origins.parquet",columns=["episode_id","b_center"])
    cases=cases.merge(original,on="episode_id",validate="one_to_one").merge(centers,on="episode_id",validate="one_to_one")
    cases=cases.sort_values("decision_ns").reset_index(drop=True)
    cases["case_id"]=[f"a{j+1}" for j in range(len(cases))]
    return cases


def main(phase):
    dest=OUT/"review"
    folder=dest/phase
    sealed=dest/"blind_review.json"
    if (phase=="outcome")!=sealed.exists():
        raise ValueError("Review order or sealed record conflicts with requested phase")
    folder.mkdir(parents=True,exist_ok=True)
    charts.REVIEW=dest
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    charts.set_style()
    rows=selected()
    index=[]; native=[]
    for r in rows.itertuples():
        case=charts.panels(r,phase=="outcome",sources)
        case["side"]="LONG" if r.action_side==1 else "SHORT"
        index.append(case)
        if phase=="outcome":
            native.append(charts.native_receipt(r,sources))
    (dest/(phase+"_cases.json")).write_text(json.dumps(dict(cases=index),indent=2),encoding="utf8")
    if phase=="outcome":
        rows.to_json(dest/"market.json",orient="records",indent=2,force_ascii=False)
        (dest/"native.json").write_text(json.dumps(native,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["prefix","outcome"]);main(p.parse_args().phase)
