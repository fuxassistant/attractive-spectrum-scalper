"""Apply the learned conditional direction only after a first flip becomes observable."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
OLD=HERE.parents[1]/"gc_break_risk_20261124/data/postflip"
sys.path.insert(0,str(OLD))
from study import queue


def evaluate(rows,action,policy,period):
    a=action
    known=rows.follow_old.notna().to_numpy()
    cash=np.where(a==1,rows.follow_old,np.where(a==-1,rows.follow_new,0.))
    supported=rows.loc[known].copy()
    supported["active_old"]=(a[known]==1).astype(int)
    supported["active_new"]=(a[known]==-1).astype(int)
    keys=["date","scale","family","session_bucket","side"]
    avg_old=supported.groupby(keys).active_old.transform("mean")
    avg_new=supported.groupby(keys).active_new.transform("mean")
    null=avg_old*supported.follow_old+avg_new*supported.follow_new
    daily=pd.Series(cash[known],index=supported.index).groupby(supported.date).sum()
    eq=np.r_[0,np.cumsum(cash[known])]
    valid=(a!=0)&known
    outcome=np.sign(supported.follow_old-supported.follow_new)
    pts=outcome!=0
    return dict(period=period,policy=policy,slots=len(rows),accepted=int(np.sum(a!=0)),known=int(np.sum(valid)),
          unknown=int(np.sum((a!=0)&~known)),old=int(np.sum(a==1)),new=int(np.sum(a==-1)),net=np.sum(cash[known]),
          matched_random=float(null.sum()),delta_random=float(np.sum(cash[known])-null.sum()),
          net_ex_best_day=float(daily.sum()-daily.max()),max_dd=float((np.maximum.accumulate(eq)-eq).max()),
          gross_win=float(np.maximum(cash[valid],0).sum()),gross_loss=float(-np.minimum(cash[valid],0).sum()),
          post_cash_auc=float(roc_auc_score(outcome[pts]>0,supported.loc[pts,"follow_after_flip_first_touch"]))
              if outcome[pts].nunique()>1 else np.nan)


def main():
    physical=pd.concat([pd.read_parquet(OLD/"history/events.parquet"),pd.read_parquet(OLD/"physical_events.parquet")],ignore_index=True)
    assert not physical.duplicated(["symbol","flip_ns"]).any() and physical.origin_id.is_unique
    p=pd.read_parquet(HERE/"runs/race/predictions.parquet")
    meta=pd.read_parquet(DATA/"meta.parquet")[["origin_id","date","entry_ns","side","scale","family","session_bucket"]]
    all_scores=p[["origin_id","fold","follow_after_flip_first_touch"]].merge(meta,on="origin_id",validate="one_to_one")
    y=pd.read_parquet(DATA/"race_labels.parquet")[["origin_id","race_class","race_maturity_ns"]]
    all_scores=all_scores.merge(y,on="origin_id",validate="one_to_one")
    admissible=all_scores[all_scores.race_class.eq(2)&all_scores.race_maturity_ns.ge(all_scores.entry_ns)].copy()
    valid=physical.merge(admissible[["origin_id","fold","session_bucket","race_maturity_ns","follow_after_flip_first_touch"]],
               on="origin_id",validate="one_to_one").sort_values(["flip_ns","origin_id"]).reset_index(drop=True)
    assert (valid.race_maturity_ns==valid.flip_ns).all()
    assert (valid.post_entry_ns[valid.post_entry_ns.ge(0)]>=valid.flip_ns[valid.post_entry_ns.ge(0)]+10**8).all()
    # The reference midpoint for the original ±4 test must itself have been observable at this new decision.
    assert (valid.flip_ns>=valid.entry_ns).all()
    valid["rank_action"]=0
    thresholds=[]
    for fold,g in valid.groupby("fold"):
        cutoff=pd.Timestamp(fold)
        past=admissible[(admissible.date<fold)&(admissible.date>=(cutoff-pd.Timedelta(weeks=4)).strftime("%Y-%m-%d"))&
                        (admissible.race_maturity_ns<g.flip_ns.min())]
        for (scale,family),part in g.groupby(["scale","family"]):
            stem=past[(past.scale==scale)&(past.family==family)]
            backoff=len(stem)<25
            if backoff:stem=past
            if len(stem)<25:continue
            q1,q3=stem.follow_after_flip_first_touch.quantile([.25,.75])
            score=part.follow_after_flip_first_touch
            valid.loc[part.index,"rank_action"]=np.where(score>=q3,1,np.where(score<=q1,-1,0))
            thresholds.append(dict(week=fold,scale=scale,family=family,n=len(stem),lower=q1,upper=q3,backoff=backoff))
    common=queue(valid).copy()
    reports=[]
    for period,g in [("all",common),*list(common.groupby("period"))]:
        score=g.follow_after_flip_first_touch
        choices={"old_all":np.ones(len(g),int),"new_all":-np.ones(len(g),int),
                 "conditional50":np.where(score>=.5,1,-1),"past_outer_quarters":g.rank_action.to_numpy()}
        for policy,selection in choices.items():
            reports.append(evaluate(g,selection,policy,period))
    pd.DataFrame(thresholds).to_csv(HERE/"postflip_past_quartiles.csv",index=False)
    pd.DataFrame(reports).to_csv(HERE/"postflip_cash.csv",index=False)
    common.to_parquet(HERE/"postflip_slots.parquet",index=False)
    print("canonical native events",len(physical),"first observable flips",len(valid),"reserved slots",len(common))
    print(pd.DataFrame(reports).query("period=='all'").to_string(index=False))


if __name__=="__main__":main()
