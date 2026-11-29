"""Print denominator-aware reversal scores at original and scale-specific early deadlines."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from assess import data

HERE=Path(__file__).resolve().parent


def main():
    g=data()
    metrics=[]
    for label,h in [("all_candidates",g),("common",g[g.one]),*g.groupby("base")]:
        for target,score in [("y_break","external"),("fast","external_fast")]:
            obs=h[h[target].notna()].copy()
            y=obs[target].to_numpy();p=obs[score].to_numpy(); assert np.isfinite(p).all()
            if not np.isin(y,[0,1]).all():raise ValueError("Invalid binary labels")
            weeks=[roc_auc_score(q[target],q[score]) for _,q in obs.groupby("fold_id") if q[target].nunique()==2]
            metrics.append(dict(cohort=label,task=target,known=len(y),pos=int(y.sum()),neg=int((y==0).sum()),
                positive_rate=y.mean(),mean_prediction=p.mean(),auc=roc_auc_score(y,p) if np.unique(y).size==2 else np.nan,
                week_auc=np.mean(weeks) if weeks else np.nan,scorable_weeks=len(weeks),brier=np.mean((p-y)**2)))
    pd.DataFrame(metrics).to_csv(HERE/"risk_quality.csv",index=False)
    original=np.load(HERE/"risk.npz");initial=np.load(HERE/"initial/risk.npz");n=len(initial["p"])
    np.testing.assert_array_equal(original["origin_id"][:n],initial["origin_id"])
    np.testing.assert_allclose(original["p"][:n],initial["p"],rtol=0,atol=0,equal_nan=True)
    truth=pd.read_parquet(HERE.parent/"small_bricks/early_break.parquet",columns=["origin_id","fast_signal"])
    external=np.load(HERE/"early_risk.npz")
    np.testing.assert_array_equal(external["origin_id"],truth.origin_id)
    np.testing.assert_allclose(external["y"],truth.fast_signal,equal_nan=True)
    (HERE/"risk_verification.json").write_text(json.dumps(dict(prefix_exact=n,independent_fast_labels=len(truth),
        outer=int(len(g)),common=int(g.one.sum()))))


if __name__=="__main__":main()
