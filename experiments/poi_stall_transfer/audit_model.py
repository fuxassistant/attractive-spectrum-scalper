"""Rebuild historical first-stall prefixes against the independent archived visit table."""
import json

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE
from .model import CUTOFF, FEATURES, INPUT, NS, OUT, first_stall, load_model, score_close


def audit():
    coverage = pd.read_parquet(INPUT/"visit_coverage.parquet", filters=[("origin_ns", "<", CUTOFF)])
    visits = pd.read_parquet(INPUT/"visits.parquet", filters=[("visit", "=", 1), ("visit_ns", "<", CUTOFF)])
    visits["visit_ns"] = visits.visit_ns.astype("Int64")
    subset = coverage[coverage.selected | coverage.episode_id.isin(
        coverage.groupby("split", group_keys=False).sample(n=20, random_state=857).episode_id)]
    subset = subset.merge(visits[["episode_id","visit_ns",*FEATURES]], on="episode_id", how="left",
                          validate="one_to_one")
    estimator = load_model()
    reports = []
    for day, rows in subset.groupby("date", sort=True):
        seconds = pd.read_parquet(CACHE/day/"seconds.parquet", columns=["t","bid","ask","seg"])
        for row in rows.itertuples():
            # Risk affects the features, never the time of the first stall.
            args = dict(tp_ns=row.origin_ns, side=row.side, target_zone=row.b_center,
                        risk=row.x_risk if row.visits else 1.)
            actual = first_stall(seconds, **args)
            if not row.visits:
                if actual is not None:
                    raise AssertionError(f"unexpected stall for {row.episode_id}")
                reports.append(dict(episode_id=row.episode_id, visit=False, date=day))
                continue
            when, x = actual
            if when != int(row.visit_ns):
                raise AssertionError(f"first-stall time mismatch for {row.episode_id}")
            expected = {key:getattr(row,key) for key in FEATURES}
            difference = np.max(np.abs(np.asarray(list(x.values()),dtype=float) -
                                       np.asarray([expected[key] for key in x],dtype=float)))
            np.testing.assert_allclose(list(x.values()), [expected[key] for key in x], atol=1.e-10, rtol=0.)
            q = score_close(estimator, x)
            prefix = seconds.loc[seconds.t<=when]
            when2, x2 = first_stall(prefix, **args)
            assert when == when2 and x == x2 and q == score_close(estimator,x2)
            if when > row.origin_ns:
                assert first_stall(prefix.iloc[:-1], **args) is None
            reports.append(dict(episode_id=row.episode_id, visit=True, date=day, features_max_abs=difference,
                                prefix_score_R=q, tp_s=(when-row.origin_ns)/NS))
    table = pd.DataFrame(reports)
    table.to_parquet(OUT/"prefix_audit.parquet", index=False)
    receipt = dict(cases=len(table), days=table.date.nunique(), visits=int(table.visit.sum()),
                   no_visit=int((~table.visit).sum()), exact_prefix_decisions=int(table.visit.sum()),
                   fields=len(FEATURES), max_abs_feature_difference=table.features_max_abs.max(),
                   selection="all selected historical parents in visit coverage, plus fixed-seed 20 per split")
    (OUT/"prefix_audit.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    audit()
