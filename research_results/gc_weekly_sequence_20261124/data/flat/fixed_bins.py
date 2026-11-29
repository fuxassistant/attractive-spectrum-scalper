"""Four fixed weeks: freeze causal balanced histogram boundaries before reweighting the loss."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;DATA=HERE.parent
sys.path.insert(0,str(DATA))
from build import build_frame,prior

DATES=["2025-11-03","2026-01-26","2026-04-20","2026-08-31"]


def main():
    rows,fields=build_frame();z=np.load(DATA/"arrays.npz")
    y=z["y_break"];X=rows[fields["CT"]].to_numpy(np.float32)
    flat=pd.read_parquet(HERE/"break_flat.parquet")
    np.testing.assert_array_equal(rows.origin_id,flat.origin_id)
    wfv=pd.read_csv(DATA/"break_oof_weeks.csv").set_index("test_start")
    records=[];detail=[]
    with threadpool_limits(1):
        for date in DATES:
            w=wfv.loc[date];a=int(w.test_start_idx);b=int(w.test_stop)
            known=np.flatnonzero(np.isfinite(y[:int(w.train_stop)]))
            before=joblib.load(DATA/"break_models"/(date+".joblib"))
            # Build every input, including test, using the already-fit old fold mapper;
            # no future values contribute to a threshold. Leave missing as actual NaN.
            bins=before._bin_mapper.transform(X[:b])
            v=bins.astype(np.float32)
            v[bins==before._bin_mapper.missing_values_bin_idx_]=np.nan
            scores={"balanced_original":z["p_break"][a:b],"flat_recomputed_bins":flat.p_flat.iloc[a:b].to_numpy()}
            weights={"balanced_locked":prior.sample_weights(rows.iloc[known]),"flat_locked":np.ones(len(known))}
            train_binning=None
            test_binning=None
            for name,weight in weights.items():
                model=HistGradientBoostingClassifier(**prior.SETTINGS)
                model.fit(v[known],y[known],sample_weight=weight)
                scores[name]=model.predict_proba(v[a:b])[:,1].astype(np.float32)
                # Coded nonmissing levels never exceed max_bins. Verify directly
                # that both fits assign every train/test observation identically.
                current_train=model._bin_mapper.transform(v[known])
                current_test=model._bin_mapper.transform(v[a:b])
                if train_binning is None:
                    train_binning=current_train
                    test_binning=current_test
                else:
                    np.testing.assert_array_equal(current_train,train_binning)
                    np.testing.assert_array_equal(current_test,test_binning)
            record={"origin_id":rows.origin_id.iloc[a:b].to_numpy(),"week":date,"truth":y[a:b],**scores}
            detail.append(pd.DataFrame(record));valid=np.isfinite(y[a:b])
            for name,q in scores.items():
                diff=q-scores["balanced_original"];target=y[a:b][valid]
                records.append(dict(week=date,method=name,n=valid.sum(),mean_p=q[valid].mean(),observed=target.mean(),
                    brier=np.mean((q[valid]-target)**2),auc=roc_auc_score(target,q[valid]),
                    mean_abs_change=np.mean(np.abs(diff)),max_abs_change=np.max(np.abs(diff)),
                    deviation_from_true_flat=np.mean(np.abs(q-scores["flat_recomputed_bins"]))))
            print("fixed bins",date,flush=True)
    pd.concat(detail,ignore_index=True).to_parquet(HERE/"fixed_bin_predictions.parquet",index=False)
    pd.DataFrame(records).to_csv(HERE/"fixed_bin_scores.csv",index=False)


if __name__=="__main__":main()
