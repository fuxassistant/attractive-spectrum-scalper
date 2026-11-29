"""Replay sampled landmark forecasts with every current-day stream cut at decision time."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .build import CACHE, OUT, day_bundle, unique_parents


def main():
    x = pd.read_parquet(OUT/"checkpoints.parquet")
    parents, _ = unique_parents()
    previous = {r["date"]:r["previous"] for r in json.loads((CACHE.parent/"sources.json").read_text())}
    features = [k for k in x if k.startswith(("x_","d_"))]
    records = []
    for (phase,lag),pop in x.groupby(["split","lag_min"]):
        for row in pop.sample(min(2,len(pop)),random_state=18847).itertuples():
            p = parents.loc[parents.episode_id.eq(row.episode_id)]
            cut = row.checkpoint_ns
            rebuilt, _, _ = day_bundle(row.date,previous[row.date],p,cutoff=cut)
            here = pd.DataFrame(rebuilt).set_index("lag_min").loc[lag].reindex(features).to_numpy(float)
            original = np.asarray([getattr(row,c) for c in features],float)
            np.testing.assert_allclose(here,original,rtol=0,atol=1e-10,equal_nan=True)
            records.append(dict(phase=phase,episode_id=row.episode_id,cut_ns=int(cut),lag_min=int(lag)))
    with (OUT/"checkpoints.parquet").open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    receipt = dict(checks=len(records),feature_count=len(features),examples=records,
                   checkpoint_sha256=digest)
    (OUT/"prefix_verification.json").write_text(json.dumps(receipt,indent=2))
    visits = pd.read_parquet(OUT/"visits.parquet")
    source = visits[(visits.visit==1)&(visits.release!="UNKNOWN")].set_index("episode_id")
    frozen = joblib.load(OUT/"visit_models.joblib")
    issued = pd.read_parquet(OUT/"visit_forecasts.parquet")
    proba_cols = ["p_"+k for k in frozen["classes"]]
    for tag, forecasts in issued.groupby("model"):
        data = source.loc[forecasts.episode_id]
        arm = frozen["variants"][tag]
        with threadpool_limits(2):
            predicted = arm["model"].predict_proba(data[arm["columns"]]) if arm["columns"] else np.tile(arm["prior"],(len(data),1))
        np.testing.assert_allclose(predicted,forecasts[proba_cols],rtol=0,atol=1e-10)
    hashes = {}
    for path in [CACHE.parent/"sources.json",OUT.parent/"poi_exit_reentry"/"origins.parquet",
                 OUT/"checkpoints.parquet",OUT/"episodes.parquet",OUT/"coverage.parquet",
                 OUT/"visit_models.joblib",OUT/"visits.parquet",OUT/"visit_forecasts.parquet"]:
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream,"sha256").hexdigest()
    metadata = dict(archive="GC native best-book on supported one-second grid",
                    horizon_minutes=90,cutoff="17:00 America/New_York; same quote segment",
                    eligible="previous TP fill on parent ordered routes; source+clock+side+B linked through parent_links",
                    current_state="60s abs displacement/path<=.22, range60<=.6*range300, >=30 of last 60s within $1 of B",
                    visit_start="30 consecutive observed friction samples",visit_end="30 consecutive observed clear samples",
                    target="from first active visit until original TP +90min: 30 consecutive strictly future 1s midpoint samples >=+1.5 or <=-1.5 relative to B signed by parent; next established friction also competes; gap censored",
                    first_fit="resolved first visit per candidate; NEW_VISIT and NO_RELEASE combined as OTHER",
                    split="train through March 2026, calibration April-May, known development test June to September 1",
                    model_names=list(frozen["variants"]),model_rows_reproduced=len(issued),
                    all_visits=len(visits),source_hashes=hashes)
    (OUT/"visit_contract.json").write_text(json.dumps(metadata,indent=2))
    print(len(records),len(features))


if __name__=="__main__":
    main()
