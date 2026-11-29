"""Build an offline index of every mechanical proposal, with two separately censored clocks."""
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[2]/"research_results"
BASE = RUN/"renko_passage_atlas"


def main():
    meta = pd.read_parquet(RUN/"gc_weekly_sequence_20261124/data/meta.parquet")
    d = meta.merge(pd.read_parquet(BASE/"paths.parquet"),on=["origin_id","entry_ns"],validate="one_to_one")
    fields = ["origin_id","prior_bricks","prior_net","net_before_last_print","last_print_net","confirm_batch",
              "prior_seconds","confirm_seconds","poi_up_distance","poi_down_distance"]
    d = d.merge(pd.read_parquet(BASE/"map_features.parquet",columns=fields),on="origin_id",validate="one_to_one")
    coverage = pd.read_parquet(BASE/"map_origin_coverage.parquet").set_index("origin_id")
    out = d[["origin_id","scale","family","side","fold_id"]].copy()
    out["utc"] = pd.to_datetime(d.signal_ns,unit="ns",utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    out["bid"], out["ask"] = d.entry_bid, d.entry_ask
    # Integer nanosecond *differences* fit exactly into browser doubles for a session.
    out["support"] = (d.support_end_ns-d.entry_ns).where(d.entry_known,-1)
    for value in [4,8,12]:
        for side in ["long","short"]:
            clock=d[f"{side}_hit{value}_ns"]
            out[f"{side}{value}"] = (clock-d.entry_ns).where(clock>=0,-1)
            out[f"{side}_risk{value}"] = d[f"{side}_mae{value}"]
    for key in fields[1:]:
        out[key] = d[key].round(3)
    out["left_limited"] = d.origin_id.map(coverage.left_limited_previous_run)
    single = pd.read_parquet(BASE/"map_single_counter.parquet", columns=[
        "origin_id","coverage","trend_bodies","trend_net","trend_seconds"])
    single = single.rename(columns={"coverage":"single_coverage"})
    trend = ["trend_bodies","trend_net","trend_seconds"]
    single.loc[single.single_coverage.ne("full"),trend] = np.nan
    out = out.merge(single,on="origin_id",how="left",validate="one_to_one")
    assert out.trend_bodies.notna().equals(out.single_coverage.eq("full"))
    counts = pd.read_parquet(BASE/"clock/arrival.parquet")
    counts = counts.drop(columns=["scale","entry_ns"])
    out = out.merge(counts,on="origin_id",validate="one_to_one")
    assert len(out)==48203 and out.origin_id.is_unique
    dest = BASE/"openings"
    dest.mkdir(exist_ok=True,parents=True)
    keys=json.dumps(out.columns.tolist())
    (dest/"records.js").write_text("const openingColumns="+keys+";\nconst openingRows="+
                                   out.to_json(orient="values",double_precision=5)+";\n",encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("openings.html"),dest/"index.html")
    # Verify every displayed time/horizon/state against the native event labels.
    for side in ["long","short"]:
        for value in [4,8,12]:
            for mins in [5,15,30]:
                clock=out[f"{side}{value}"]
                end=mins*60*10**9
                status=np.where(clock.between(0,end),"HIT",np.where(out.support>=end,"MISS","UNKNOWN"))
                np.testing.assert_array_equal(status,d[f"{side}_state{value}_{mins}"])
    print(len(out),"rows; 18 reproduced state columns")


if __name__=="__main__":
    main()
