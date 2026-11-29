"""Hold the first trade and its public signal fixed and vary only subsequent order latency."""
import numpy as np
import pandas as pd

from experiments.poi_persistence.evaluate import LATERAL, choose_at_signal
from .accounts import OUT, align_choices, inputs, paired, shared_days, track


POLICIES = ("snapshot", "snapshot_probe", "archive", "combined", "combined_zero",
            "combined_probe", "wait", "fixed_repeat", "fixed_flip")


def main():
    original, gates = inputs()
    base = original["one_shot"]
    same = original["signal_same_1"]
    public = same.signal.isin(LATERAL)
    scores = pd.read_parquet(OUT / "choices.parquet", filters=[("fold", "==", "test")])
    choices = {k: align_choices(same, g) for k, g in scores.groupby("policy") if k in POLICIES}
    receipts = pd.read_parquet(OUT / "latency_paths.parquet")
    group_keys = ["continuation_ms", "rule"]
    assert not receipts.duplicated(group_keys+["episode_id"]).any()
    cases = same.loc[public, "episode_id"]
    books, summaries = {}, []
    for latency, data in receipts.groupby("continuation_ms"):
        arms = {}
        for rule, paths in data.groupby("rule"):
            adjusted = original[rule].set_index("episode_id").copy()
            source = paths.set_index("episode_id")
            assert set(source.index) == set(cases)
            cols = [c for c in source.columns if c in adjusted and c != "latency_ms"]
            adjusted.loc[source.index, cols] = source[cols]
            arms[rule] = adjusted.reset_index()[base.columns]
        for name, policy in choices.items():
            frame = choose_at_signal(arms["signal_same_1"], arms["signal_flip_1"], base, policy, name)
            stats, ledger = track(frame, gates["all"])
            books[latency, name] = ledger
            summaries.append(dict(continuation_ms=latency, policy=name, **stats))
    assert set(k[0] for k in books) == {100, 250}
    rows = []
    for (ms, name), book in books.items():
        for period in ("late", "atlas8"):
            window = (np.ones(len(book), bool) if period=="late"
                      else book.date.between("2026-07-06","2026-08-30").to_numpy())
            left = book[window]
            right = books[ms, "wait"][window]
            fixed_support = shared_days([books[v,n][window] for v in (100,250) for n in (name,"wait")])
            for support, allowed in (("pair", shared_days([left,right])), ("both_latencies", fixed_support)):
                rows.append(dict(period=period, continuation_ms=ms, policy=name, support=support,
                                 **paired(left, right, allowed)))
    pairs = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "account_pairs.csv").query("cohort=='all' and control=='wait' and support=='pair'")
    recreated = pairs.query("continuation_ms==100 and support=='pair' and policy!='wait'")
    cmp = recreated.merge(old, on=["period","policy"], suffixes=("", "_old"), validate="one_to_one")
    assert len(cmp) == len(recreated)
    for field in ("days", "onsets", "net", "base", "delta", "units", "lo_day", "hi_day"):
        np.testing.assert_allclose(cmp[field], cmp[field+"_old"], rtol=0, atol=1e-9)
    pairs.to_csv(OUT / "latency_pairs.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "latency_accounts.csv", index=False)


if __name__ == "__main__":
    main()
