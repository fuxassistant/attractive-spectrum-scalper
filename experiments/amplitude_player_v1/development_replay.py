"""Score the two later development years with the exact account opening and protection rules."""
import argparse
from pathlib import Path

import pandas as pd

from .account import analyze, choose_entries, choose_exits, score_book


def run(root):
    predictions = root/"learner_dev_v1"/"predictions"
    books, cohorts = [], {}
    for year in (2024, 2025):
        nodes = root/"events_dev_v1"/str(year)
        x = pd.read_parquet(nodes/"events.parquet")
        episodes = pd.read_parquet(nodes/"episodes.parquet")
        v = pd.read_parquet(predictions/f"entry_predictions_{year}.parquet")
        gates = pd.read_parquet(predictions/f"stop_predictions_{year}.parquet")
        if set(x.event_id) != set(v.event_id) or set(x.event_id) != set(gates.event_id):
            raise ValueError("Development predictions do not cover their original market")
        plans = choose_entries(episodes, v)
        states = choose_exits(plans, x, gates)
        money = pd.read_parquet(root/"execution_dev_v1"/str(year)/"ledger.parquet")
        book = score_book(states, money)
        books.append(book)
        cohorts[str(year)] = set(book.date)
    analyze(pd.concat(books,ignore_index=True),cohorts,root/"development_accounts_v1")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    run(p.parse_args().root)
