"""Verify complete replay records using an independent chronological loop."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    data = Path(__file__).resolve().parents[2]/"research_results/entry_retest_study"
    out = data/"policy"
    receipt = json.loads((out/"receipt.json").read_text())
    assert receipt["paths_sha256"] == hashlib.sha256((data/"paths.parquet").read_bytes()).hexdigest()
    d = pd.read_parquet(data/"paths.parquet")
    forecasts = pd.read_parquet(out/"predictions.parquet")
    ledger = pd.read_parquet(out/"ledger.parquet")
    accounts = pd.read_csv(out/"accounts.csv").set_index("policy")
    cuts = json.loads((out/"training.json").read_text())
    for it in cuts:
        previous = d[(d.fold_id<it["fold_id"]) & (d.retest_ns>=0) & d.cash_close.notna() & d.cash_base.notna()]
        previous = previous[(previous.exit_close<it["cutoff_ns"]) & (previous.exit_base<it["cutoff_ns"])]
        assert len(previous)==it["pairs"]
        if len(previous):
            assert int(previous[["exit_close","exit_base"]].to_numpy().max())==it["max_label_ns"]<it["cutoff_ns"]
    keep = d.context_threshold.ne(0)
    bad = keep & (d.cash_base.isna() | d.cash_close.isna())
    days = set(d.date)-set(d.date[bad])
    assert sorted(map(str,days)) == sorted(receipt["fixed_dates"])
    input_rows = list(d.itertuples(index=False))
    for policy, choices in forecasts.groupby("policy"):
        np.testing.assert_array_equal(choices.origin_id,d.origin_id)
        if choices.score.notna().any():
            np.testing.assert_allclose(choices.score,
                                       choices.p_gain*choices.avg_gain - choices.p_loss*choices.avg_loss,
                                       equal_nan=True)
            np.testing.assert_array_equal(choices.score.gt(0),choices.close)
        if policy=="fast_rule":
            np.testing.assert_array_equal(choices.close, (d.retest_ns>=0) & (d.retest_seconds<=10))
        observed = ledger[ledger.policy==policy]
        expected = []
        released = -1
        for row,close in zip(input_rows,choices.close):
            assert not close or row.retest_ns>=row.entry_ns
            if row.context_threshold==0 or row.signal_ns<released:
                continue
            cash = row.cash_close if close else row.cash_base
            end = row.exit_close if close else row.exit_base
            released = end if end>=0 else row.signal_ns+901_000_000_000
            expected.append((row.origin_id, close, cash, end))
        actual = observed[["origin_id","close","cash","exit_ns"]].reset_index(drop=True)
        witness = pd.DataFrame(expected,columns=actual.columns)
        pd.testing.assert_frame_equal(witness,actual,check_dtype=False)
        account = accounts.loc[policy]
        assert account.known==actual.cash.notna().sum() and account.unknown==actual.cash.isna().sum()
        np.testing.assert_allclose(account.cash, actual.cash.sum())
        complete = observed[observed.date.isin(days)]
        assert complete.cash.notna().all() and len(complete)==account.fixed_trades
        np.testing.assert_allclose(complete.cash.sum(),account.fixed_cash)
    result = dict(independently_replayed_policies=len(accounts),slots_verified=len(ledger),
                  proposals_per_policy=len(d),past_only_cuts=len(cuts),common_dates=len(days))
    (out/"verification.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
