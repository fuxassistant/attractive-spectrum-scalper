"""Reconcile the independent clock and POI-contact accounts with the common book."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .build import OUT
from .contact import decide
from .learn import week_interval


def run():
    days = pd.read_csv(OUT / "account_daily.csv")
    expected = days[days.policy == "poi_edge_clock"].set_index(["split","day"]).net
    c = pd.read_csv(OUT / "contact_days.csv")
    baseline = c[c.policy == "take_first"].set_index(["split","day"]).net
    np.testing.assert_allclose(baseline.sort_index(),expected.sort_index(),equal_nan=True)
    clock = pd.read_csv(OUT / "clock_days.csv").query("arm == 'poi_edge_clock'").copy()
    clock["net"] = clock.known_pnl.where(clock.unknown == 0)
    entered = clock.set_index(["split","day"]).net
    np.testing.assert_allclose(entered, expected.loc[entered.index], equal_nan=True)
    f = pd.read_parquet(OUT / "contact_decisions.parquet")
    assert f.candidate_id.is_unique and (f.second_published_ns <= f.contact_ns).all()
    altered = f.copy()
    late = altered.split != "train"
    altered.loc[late, ["close_cash","hold_cash"]] = [-1e8,1e8]
    a, spec = decide(altered)
    np.testing.assert_array_equal(a, f.expected_advantage)
    assert spec == json.loads((OUT / "contact_tree.json").read_text())
    comparisons = []
    for split, group in c.groupby("split"):
        table = group.pivot(index="day", columns="policy", values="net")
        for target in ("take_first","shifted_second","learn_at_touch"):
            paired = (table.seek_second - table[target]).dropna()
            lo, hi, weeks = week_interval(paired)
            comparisons.append(dict(split=split,control=target,days=len(paired),weeks=weeks,
                paired_sum=paired.sum(),mean_per_day=paired.mean(),ci_low=lo,ci_high=hi,
                without_best_5_days=paired.sum()-paired.nlargest(5).sum()))
    pd.DataFrame(comparisons).to_csv(OUT / "contact_comparisons.csv",index=False)
    anchors = Path(__file__).with_name("REPORT_RU.md")
    links = re.findall(r"\]\(([^)]+)\)", anchors.read_text(encoding="utf8"))
    for name in links:
        if not (anchors.parent / name).is_file():
            raise FileNotFoundError(name)
    report = dict(contact_reconciled_days=len(baseline),clock_reconciled_days=len(entered),
        post_training_contact_labels_perturbed=int(late.sum()),frozen_predictions_unchanged=True,
        second_zone_publications_checked=len(f),report_links_verified=len(links))
    (OUT / "verification.json").write_text(json.dumps(report,indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
