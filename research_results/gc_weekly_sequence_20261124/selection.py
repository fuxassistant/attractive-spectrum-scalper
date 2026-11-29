"""Quantify the cost of picking the nicest model on repeated weekly tests."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def distribution(matrix,base):
    """All 2^11 shared sign changes of four-week paired blocks; exploratory family correction."""
    names=matrix.columns.tolist()
    values=matrix.to_numpy()
    uplift=values[:,[names.index(base)]]-values
    blocks=uplift.reshape(11,4,-1).sum(axis=1)
    signs=np.asarray(list(product([-1,1],repeat=11)),dtype=np.int8)
    perturb=signs@blocks/44
    observed=uplift.mean(axis=0)
    endpoints=[]
    for j,n in enumerate(names):
        endpoints.append(dict(variant=n,reference=base,mean_week_loss=values[:,j].mean(),
            reduction=observed[j],positive_weeks=np.sum(uplift[:,j]>1e-10),
            p_one_sided=np.mean(perturb[:,j]>=observed[j]-1e-12),
            p_within_grid=np.mean(perturb.max(axis=1)>=observed[j]-1e-12)))
    return pd.DataFrame(endpoints)


def main():
    z=pd.read_parquet(HERE/"evaluation/ledger.parquet",columns=["origin_id","week","common","y_follow"])
    records=[]; checks=[]
    all_scores=[]
    for family,base in [("lstm","base"),("mamba","mamba_core")]:
        p=pd.read_parquet(HERE/family/"predictions.parquet",columns=["variant","origin_id","p_follow"])
        p=p.merge(z,on="origin_id",validate="many_to_one")
        p=p[p.y_follow.notna()&p.p_follow.notna()].copy()
        prob=np.clip(p.p_follow,1e-6,1-1e-6)
        p["loss"]=-p.y_follow*np.log(prob)-(1-p.y_follow)*np.log1p(-prob)
        for cohort,g in [("all_fixed",p),("common",p[p.common])]:
            weeks=g.groupby(["week","variant"]).loss.mean().unstack().dropna(axis=1)
            assert len(weeks)==44 and base in weeks
            d=distribution(weeks,base)
            records.append(d.assign(family=family,cohort=cohort))
            if cohort!="all_fixed":continue
            week_names=weeks.columns
            possible=[s for s in week_names if "adaptive" not in s and "frozen" not in s and "lag4" not in s]
            mat=weeks[possible]
            for i,t in enumerate(mat.index):
                valid=mat.iloc[max(0,i-4):i].mean() if i else None
                winner=valid.idxmin() if i else base
                checks.append(dict(family=family,week=t,previous_weeks=min(i,4),selected=winner,
                    realized_loss=mat.loc[t,winner],base_loss=mat.loc[t,base],
                    hindsight_best=mat.loc[t].min(),fixed_full_hindsight=mat.loc[t,mat.mean().idxmin()]))
        base_rows=p[p.variant.eq(base)&p.common]
        all_scores.append(base_rows[["origin_id","week","loss"]].rename(columns={"loss":family}))
    pd.concat(records).to_csv(HERE/"search_uncertainty.csv",index=False)
    pd.DataFrame(checks).to_csv(HERE/"search_selection.csv",index=False)
    paired=all_scores[0].merge(all_scores[1],on=["origin_id","week"],validate="one_to_one")
    paired.groupby("week")[["mamba","lstm"]].mean().to_csv(HERE/"core_same_rows_week.csv")
    print("verified",len(paired),"paired common direction labels, 44 weekly blocks",flush=True)


if __name__=="__main__":main()
