"""Calibrate 15-minute side confidence and expose mixed geometric/cash correctness."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    source=pd.read_parquet(HERE/"runs/core/predictions.parquet")
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet")
    d=ledger[ledger.common].merge(source[["origin_id","p_follow"]],on="origin_id",validate="one_to_one")
    d["confidence"]=pd.cut(d.p_follow,[0,.40,.45,.50,.55,.60,1],right=False,include_lowest=True)
    d["model_side"]=np.where(d.p_follow>=.5,1,-1)
    d["own_cash"]=np.where(d.model_side.eq(1),d.follow,d.opp)
    both=d.follow.notna()&d.y_follow.notna()
    d["event_correct"]=np.where(d.y_follow.notna(),d.y_follow.eq(d.model_side.eq(1).astype(int)),np.nan)
    d["geometric_right_cash_loss"]=(d.event_correct.eq(1)&d.own_cash.lt(0)).where(both).astype(float)
    d["cash_correct"]=(d.follow.gt(d.opp).eq(d.model_side.eq(1))).where(
        d.follow.notna()&d.follow.ne(d.opp)).astype(float)
    rows=[]
    for band,g in d.groupby("confidence",observed=True):
        rows.append(dict(p_interval=str(band),slots=len(g),n_first=g.y_follow.notna().sum(),
                        n_money=g.follow.notna().sum(),mean_p=g.p_follow.mean(),first_follows=g.y_follow.mean(),
                        chosen_first_hit_correct=g.event_correct.mean(),chosen_beats_opposite=g.cash_correct.mean(),
                        first_correct_but_negative=g.geometric_right_cash_loss.sum(min_count=1),
                        model_cash=g.own_cash.sum(min_count=1),follow_cash=g.follow.sum(min_count=1),
                        invert_cash=g.opp.sum(min_count=1)))
    f=pd.DataFrame(rows)
    f.to_csv(HERE/"confidence_common.csv",index=False)
    print(f.to_string(index=False))


if __name__=="__main__":main()
