"""Attribute the historical 50% gate's economic excess to admission and side on admitted slots."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evaluation"))
from evaluate import ci, matched_random


def main():
    ledger = pd.read_parquet(HERE.parent / "evaluation/ledger.parquet")
    slots = ledger[ledger.common & ledger.follow.notna() & ledger.opp.notna()].copy()
    records = []
    weekly_records = []
    for name in ["core", "no_break"]:
        pred = pd.read_parquet(HERE / "runs" / name / "predictions.parquet", columns=["origin_id", "action_rank50"])
        rows = slots.merge(pred, on="origin_id", validate="one_to_one").reset_index(drop=True)
        action = rows.action_rank50.to_numpy(int)
        active = action != 0
        actual = np.where(active, np.where(action == 1, rows.follow, rows.opp), 0.)
        null = matched_random(rows, np.ones(len(rows), dtype=bool), action)
        # Shuffle sides only within the actual gate. Keep the original cell counts
        # for follow and invert among admitted signals in their usual market context.
        random_side = np.zeros(len(rows))
        random_side[active] = matched_random(rows[active], np.ones(active.sum(), dtype=bool), action[active])
        side = actual - random_side
        gate = random_side - null
        state = pd.DataFrame(dict(week=rows.week, actual=actual, matched=null, conditional_side=random_side,
                                  side_contribution=side, gate_contribution=gate, both=actual-null,
                                  always_follow_on_gate=np.where(active, rows.follow, 0.),
                                  always_invert_on_gate=np.where(active, rows.opp, 0.)))
        monthly = state.groupby("week", sort=True).sum()
        weekly_records.append(monthly.assign(variant=name).reset_index())
        out = dict(variant=name, accepted_follow_known=int((action == 1).sum()), accepted_invert_known=int((action == -1).sum()))
        for field in monthly.columns:
            out[field] = monthly[field].sum()
            if field in ["gate_contribution", "side_contribution", "both"]:
                out[field + "_lo"], out[field + "_hi"] = ci(monthly[field].to_numpy())
        np.testing.assert_allclose(out["gate_contribution"] + out["side_contribution"], out["both"])
        records.append(out)
    pd.concat(weekly_records, ignore_index=True).to_csv(HERE / "rank_decomposition_weeks.csv", index=False)
    summary = pd.DataFrame(records)
    summary.to_csv(HERE / "rank_decomposition.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
