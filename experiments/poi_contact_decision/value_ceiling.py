"""Hindsight headroom for HOLD/CLOSE on identical mechanical slots and observable pairs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from account import Replay

OUT = Path(__file__).resolve().parents[2] / "research_results/poi_contact_decision"


def compare(folder, period, data_file, pred_file):
    bank = pd.read_parquet(folder/data_file)
    bank = bank[bank.fold_id.ge(0)].merge(pd.read_parquet(folder/pred_file, columns=["origin_id","score_full"]),
                                        on="origin_id", validate="one_to_one")
    bank = bank.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    slots = Replay(bank).simulate(np.zeros(len(bank),dtype=bool), check=True)[0]
    fixed = bank[slots].copy()
    fixed["either_cash"] = fixed.close_cash.where(fixed.eligible, fixed.hold_cash)
    fixed["both_known"] = fixed.hold_cash.notna() & fixed.either_cash.notna()
    complete = fixed.groupby("date").both_known.transform("all")
    result = []
    for scope, use in [("known_slots",fixed.both_known),("common_dates",complete)]:
        valid = fixed[use]
        hold = valid.hold_cash
        close = valid.either_cash
        full = np.where(valid.score_full.gt(0),close,hold)
        perfect = np.maximum(hold,close)
        result.append(dict(period=period,scope=scope,all_slots=len(fixed),n=len(valid),dates=valid.date.nunique(),
                           contacts=int(valid.eligible.sum()),improving_closes=int((close>hold).sum()),
                           hold=float(hold.sum()),all_close=float(close.sum()),learned=float(full.sum()),
                           hindsight_only=float(perfect.sum()),
                           extra_with_perfect_information=float((perfect-hold).sum())))
    touches = bank[bank.eligible].copy()
    touches["gain"] = touches.close_cash - touches.hold_cash
    groups = [("all", touches)]
    if "reaction_sign" in touches:
        groups.extend(touches.groupby("reaction_sign"))
    payouts = []
    for sign, group in groups:
        gain = group.gain.dropna()
        payouts.append(dict(period=period, group=sign, n=len(gain), positive_pct=100*(gain>0).mean(),
                            tie_pct=100*(gain==0).mean(), mean_pos=gain[gain>0].mean(),
                            mean_neg=gain[gain<0].mean(), mean_all=gain.mean(), p50=gain.median(),
                            decision_mark=group.mark.median(), elapsed_s=group.elapsed_s.median()))
    return result, payouts


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--reaction",action="store_true")
    folder=OUT/"reaction" if parser.parse_args().reaction else OUT
    rows, payouts = [], []
    for period,source,pred in [("archive","origins.parquet","predictions.parquet"),
                               ("forward","forward.parquet","forward_predictions.parquet")]:
        ceiling, groups = compare(folder,period,source,pred)
        rows.extend(ceiling)
        payouts.extend(groups)
    (folder/"value_ceiling.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    pd.DataFrame(payouts).to_csv(folder/"cash_distribution.csv",index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__=="__main__":
    main()
