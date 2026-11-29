"""All touches and departures, including candidates which never reach the 4-out/2-back pattern."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from experiments.poi_return_trend.events import OUT as OLD
from experiments.session_poi_profile.build import OUT as HISTORY, day_run
from .source import OUT

CAUSAL = ["id","origin","day","symbol","phase","stage","side","ns","deadline","center","kind","n",
          "previous_peak","older_peak","same_face","last_side","remaining","spread","offset","prior_visits",
          "move5","range5","move30","range30"]


def run():
    old=pd.read_parquet(OLD/"events.parquet").query("day=='2026-09-01' and bank=='clock'")
    new=pd.read_parquet(OUT/"outcomes/all_event_routes.parquet").query("bank=='clock'")
    events=pd.concat([old,new],ignore_index=True)
    with ThreadPoolExecutor(2) as pool:
        batches=list(pool.map(day_run,(g for _,g in events.groupby("day",sort=True))))
    df=pd.DataFrame([r for rows,_ in batches for r in rows])
    ref=pd.read_parquet(HISTORY/"episodes.parquet").query("day=='2026-09-01'").set_index("id").sort_index()
    rerun=df[df.day=="2026-09-01"].set_index("id").sort_index()
    assert rerun.index.equals(ref.index)
    for key in CAUSAL[1:]:
        if pd.api.types.is_numeric_dtype(ref[key]):
            np.testing.assert_allclose(rerun[key],ref[key],rtol=0.,atol=1e-8,equal_nan=True)
        else:
            assert (rerun[key]==ref[key]).all(),key
    df=df.query("day>'2026-09-01'").merge(events[["event_id","bank","origin_ns","clock"]],
                                           left_on="origin",right_on="event_id",validate="many_to_one")
    inputs=CAUSAL+["bank","origin_ns","clock"]
    assert df.id.is_unique and (df.origin_ns<=df.ns).all()
    df.sort_values(["ns","id"])[inputs].to_parquet(OUT/"inputs/contact_stream.parquet",index=False,compression="zstd")
    labels=[c for c in df if c.split("_")[0] in ("fade","push","fade4","push4","wide","add","delay","extra")]
    df[["id","day",*labels]].to_parquet(OUT/"outcomes/contact_stream_actions.parquet",index=False,compression="zstd")


if __name__=="__main__":
    run()
