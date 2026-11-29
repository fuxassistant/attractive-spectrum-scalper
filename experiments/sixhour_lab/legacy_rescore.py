"""Reconcile the outcome-dependent subsets in saved ledgers without changing orders."""
import argparse
import json

import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import summarize_daily
from .legacy_trades import summarize


def rescore_native():
    refreshed = 0
    for folder in sorted(DEST.glob("*_oneway*")):
        for file in sorted(folder.glob("*_days.csv")):
            target = folder/(file.name.removesuffix("_days.csv")+"_scores.csv")
            if not target.is_file():
                continue
            d = pd.read_csv(file)
            if not {"arm","day","net","quoted","orders"}.issubset(d.columns):
                continue
            old = pd.read_csv(target)
            if "support" not in old or "same_strict_days" not in set(old.support):
                continue
            subset = old[old.support=="same_strict_days"]
            if (subset.known==subset.paired_known_days).all():
                continue
            results = summarize_daily(d)
            key = ["arm","split","support"]
            left = results[results.support=="strict"].set_index(key).sort_index()
            right = old[old.support=="strict"].set_index(key).sort_index()
            assert left.index.equals(right.index) and np.allclose(left.known,right.known)
            assert np.allclose(left.settled.fillna(0),right.settled.fillna(0))
            temp = target.with_suffix(".partial")
            results.to_csv(temp,index=False)
            temp.replace(target)
            refreshed+=1
    return refreshed


def rescore_trades():
    refreshed = 0
    for folder in sorted(RESULT.glob("seed31_oneway*")):
        if not (folder/"trade_paths.parquet").is_file():
            continue
        fee = float(folder.name.split("oneway")[1])
        paths = pd.read_parquet(folder/"trade_paths.parquet")
        calendar = pd.read_parquet(folder/"realized_days.parquet",columns=["day","model"])
        calendar = pd.DatetimeIndex(calendar.loc[calendar.model=="enriched_adaptive","day"].unique()).sort_values()
        reference = json.loads((folder/"account_audit.json").read_text())["policies"]["enriched_adaptive"]
        assert len(paths)==reference["closed_trades"] and abs(paths.parent.sum()-reference["closed_trade_pnl"])<1e-5
        summarize(paths,calendar,folder,fee)
        s = pd.read_csv(folder/"trade_alternatives.csv").query("year=='all'")
        by_policy = s.set_index("variant")
        for name in ("parent","timer6","timer15","timer30","timer60","trail"):
            assert by_policy.loc[name,"orders"]==len(paths)
        refreshed+=1
    return refreshed


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native-only",action="store_true")
    args=p.parse_args()
    print("updated paired calendar files",rescore_native(),flush=True)
    if not args.native_only:
        print("verified and reaggregated position cohorts",rescore_trades(),flush=True)
