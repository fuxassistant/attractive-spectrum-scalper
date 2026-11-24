"""Concordance only between homogeneous same-date, same-window, same-mechanic, same-side opportunities."""
import argparse
import numpy as np
import pandas as pd
from evaluate import auc
from ledger import HERE


def slices(by, ledger):
    values=ledger.groupby(by,sort=False,dropna=False).indices
    return list(values.values())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pred",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--variants",nargs="+")
    args=parser.parse_args()
    ledger=pd.read_parquet(HERE/"ledger.parquet")
    g=ledger[ledger.common].sort_values("signal_ns").reset_index(drop=True)
    pred=pd.read_parquet(args.pred)
    if "variant" not in pred:pred["variant"]=args.name
    if args.variants:pred=pred[pred.variant.isin(args.variants)]
    strata=slices(["date","session_bucket","base","side"],g)
    results=[]
    for variant,p in pred.groupby("variant"):
        p=p.set_index("origin_id",verify_integrity=True).loc[g.origin_id].reset_index()
        tasks=[("y_follow","p_follow"),("y_reach","p_reach"),("y_break","p_break"),("y_cash_side","p_follow")]
        if "p_break_external" in p:tasks.append(("y_break","p_break_external"))
        if "p_trade" in p and p.p_trade.notna().all():tasks.append(("y_cash_side","p_trade"))
        for label,score in tasks:
            if score not in p:continue
            y=g[label].to_numpy(np.float64);x=p[score].to_numpy(np.float64)
            known=np.isfinite(y)&np.isfinite(x)
            num=den=slots=valid_groups=0.
            by_week={}
            for ix in strata:
                ix=ix[known[ix]]
                if len(ix)<2:continue
                n1=np.count_nonzero(y[ix]);pairs=n1*(len(ix)-n1)
                if not pairs:continue
                stat=auc(y[ix],x[ix])
                week=g.week.iat[ix[0]]
                sums=by_week.setdefault(week,[0.,0.])
                sums[0]+=pairs*stat;sums[1]+=pairs
                num+=pairs*stat;den+=pairs;slots+=len(ix);valid_groups+=1
            weekly=np.array([a/b for a,b in by_week.values()])
            results.append(dict(variant=variant,target=label,score=score,all_slots=len(g),known=int(known.sum()),
                 pooled_auc=auc(y[known],x[known]),matched_auc=num/den if den else np.nan,matched_rows=int(slots),
                 matched_pairs=int(den),eligible_strata=int(valid_groups),all_strata=len(strata),weeks=len(weekly),
                 mean_week_auc=weekly.mean() if len(weekly) else np.nan))
    pd.DataFrame(results).to_csv(HERE/(args.name+"_conditional_auc.csv"),index=False)
    print(args.name,len(results),"conditional AUC scores")


if __name__=="__main__":main()
