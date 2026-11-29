"""Replay slower discretionary closes, retaining the original protective-order latency."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.poi_contact_decision.account import Replay
from experiments.poi_contact_decision.data import OUT, NS, catalog_for, paths

DELAYS_MS = (100, 250, 500)
DEST = OUT / "latency"


def quote_at_delayed_close(clock, bid, ask, rows, ms):
    manual = rows.decision_ns.to_numpy() + ms * 1_000_000
    trigger = rows.hold_trigger_ns.to_numpy()
    protective = np.where(trigger >= 0, trigger + 100_000_000, np.iinfo(np.int64).max)
    at = np.minimum(manual, protective)
    ok = at <= clock[-1]
    ix = clock.searchsorted(at, side="right") - 1
    ei = clock.searchsorted(rows.entry_ns.to_numpy(), side="right") - 1
    sign = rows.side.to_numpy()
    paid = np.where(sign == 1, ask[ei], bid[ei])
    out = np.where(sign == 1, bid[ix], ask[ix])
    return pd.DataFrame(dict(origin_id=rows.origin_id.to_numpy(), delay_ms=ms,
                             fill_ns=np.where(ok, at, -1), cash=np.where(ok, sign*(out-paid)/NS, np.nan),
                             protected_first=(protective < manual) & ok))


def collect(frame, forward):
    catalog = catalog_for(forward)
    def one(item):
        day, subset = item
        return [quote_at_delayed_close(clock, bid, ask, group, delay)
                for group, clock, bid, ask in paths.quote_segments(day, subset, catalog)
                for delay in DELAYS_MS]
    contacts = frame[frame.eligible]
    blocks = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for chunk in pool.map(one, contacts.groupby("date")):
            blocks.extend(chunk)
    records = pd.concat(blocks, ignore_index=True)
    assert len(records) == len(contacts)*len(DELAYS_MS)
    normal = records.query("delay_ms == 100").set_index("origin_id").loc[contacts.origin_id]
    np.testing.assert_array_equal(normal.fill_ns, contacts.close_exit_ns)
    np.testing.assert_allclose(normal.cash, contacts.close_cash, atol=1e-9, equal_nan=True)
    return records


def compare(frame, annotations, predictions, period):
    frame = frame.merge(predictions[["origin_id","score_full"]],on="origin_id",validate="one_to_one")
    frame = frame.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    summaries = []
    for delay in DELAYS_MS:
        measured = annotations[annotations.delay_ms.eq(delay)].set_index("origin_id")
        frame["close_cash"] = frame.origin_id.map(measured.cash)
        # Mapping a sparse integer timestamp through float64 would round nanoseconds.
        frame["close_exit_ns"] = measured.fill_ns.reindex(frame.origin_id, fill_value=-1).to_numpy()
        replay = Replay(frame)
        for name, close in [("hold", np.zeros(len(frame),bool)),("all",frame.eligible.to_numpy()),
                            ("full",frame.score_full.gt(0).to_numpy())]:
            picked, cash, daily, missing = replay.simulate(close,check=True)
            voted = picked & close
            move = frame.loc[voted,"close_cash"]-frame.loc[voted,"mark"]
            superseded = measured.protected_first.reindex(frame.loc[voted,"origin_id"],fill_value=False)
            summaries.append(dict(period=period, delay_ms=delay, policy=name, total=int(picked.sum()),
                                  voted_close=int(voted.sum()), protective_first=int(superseded.sum()),
                                  unknown=int(missing.sum()), known_cash=float(daily.sum()),
                                  full_dates=int((missing==0).sum()), clean_cash=float(daily[missing==0].sum()),
                                  mean_fill_minus_decision_mark=float(move.mean()) if len(move) else np.nan))
    return summaries


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--collect",action="store_true")
    args=p.parse_args()
    DEST.mkdir(exist_ok=True)
    summary=[]
    for period,source,pred in [("archive","origins","predictions"),("forward","forward","forward_predictions")]:
        frame=pd.read_parquet(OUT/f"{source}.parquet")
        frame=frame.loc[frame.fold_id.ge(0)].reset_index(drop=True)
        receipt=DEST/f"{period}.parquet"
        if args.collect:
            collect(frame,period=="forward").to_parquet(receipt,index=False)
        else:
            summary.extend(compare(frame,pd.read_parquet(receipt),pd.read_parquet(OUT/f"{pred}.parquet"),period))
    if summary:
        result=pd.DataFrame(summary)
        result.to_csv(DEST/"comparison.csv",index=False)
        print(result.to_string(index=False))


if __name__=="__main__":
    main()
