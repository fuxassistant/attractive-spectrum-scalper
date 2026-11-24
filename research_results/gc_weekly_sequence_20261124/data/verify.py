"""Recompute individual decision-time sequences by backwards scalar traversal of raw minute prefixes."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits
from build import HERE, OLD, LABELS, NS, MIN, STEPS, CHANNELS, HORIZONS, build_frame, sha


def oracle(row, minute):
    before=minute[(minute.available_ns<=row.signal_ns)&(minute.t_ns<=row.signal_ns)].sort_values("t_ns",ascending=False)
    result=np.full((STEPS,len(CHANNELS)),np.nan,np.float32); result[:,-1]=0.
    last_time=None
    if before.empty or before.selector_ns.iat[0]>row.signal_ns or row.signal_ns-before.t_ns.iat[0]>75*NS: return result
    for i,b in enumerate(before.itertuples(index=False)):
        if i>=STEPS or b.epoch!=row.epoch or not b.valid or b.t_ns-MIN<row.segment_start: break
        if last_time is not None and last_time-b.t_ns!=MIN: break
        last_time=b.t_ns
        side=row.side; scale=row.scale
        move=b.c-b.o; width=b.h-b.l
        cp=side*(2*(b.c-b.l)/width-1) if width else 0.
        v=(side*move/scale, width/scale, cp, np.log1p(b.qty),
           np.log1p(b.qty/abs(move)) if move else np.nan,
           side*b.imb/b.qty if b.qty else np.nan,
           side*(b.c-b.turnover/b.qty)/scale if b.qty else np.nan,
           np.log1p(b.qty/width) if width else np.nan,1.)
        result[STEPS-1-i]=v
    return result


def main():
    pack=np.load(HERE/"arrays.npz"); x=pack["seq"]
    m=pd.read_parquet(HERE/"meta.parquet"); rows,groups=build_frame()
    assert np.array_equal(m.origin_id,rows.origin_id) and np.array_equal(pack["origin_id"],rows.origin_id)
    np.testing.assert_allclose(pack["static"],rows[groups["C"]].to_numpy(np.float32),equal_nan=True)
    assert set(groups["C"]).isdisjoint({"net_base","entry_price","entry_mid","support_end_ns","flip_ns","label_known","cash_follow","exit_ns","first_15"})
    assert np.array_equal(x[:,:,-1].sum(axis=1),m.available_history_minutes)
    assert np.isnan(x[:,:,:-1][x[:,:,-1]==0]).all()
    minutes=pd.read_parquet(OLD/"features/minutes.parquet")
    previous=minutes.shift(1)
    adjacent=(minutes.valid&previous.valid.eq(True)&minutes.epoch.eq(previous.epoch)&
              minutes.symbol.eq(previous.symbol)&minutes.utc_date.eq(previous.utc_date)&
              minutes.t_ns.sub(previous.t_ns).eq(MIN))
    np.testing.assert_array_equal(minutes.o[adjacent],previous.c[adjacent])
    # Stratify without labels: age, support, mechanics, source joins, and 2 rows per week.
    ids=list(m.groupby("fold_id").sample(n=2,random_state=271).index)
    for _,g in m.groupby(["scale","family","available_history_minutes"]):
        ids.append(g.index[len(g)//2])
    ids=np.unique(ids)
    minute_groups={g:k for g,k in minutes.groupby("utc_date")}
    for i in ids:
        r=m.iloc[i]; bars=minute_groups[r.utc_date]
        np.testing.assert_allclose(x[i],oracle(r,bars),rtol=2e-6,atol=2e-6,equal_nan=True)
    folds=json.loads((HERE/"folds.json").read_text()); p=pack["p_break"]
    stages={}
    for name in ["initial","interim","spring","summer"]:
        folder=HERE/name
        if not (folder/"arrays.npz").exists():
            continue
        with np.load(folder/"arrays.npz") as preview:
            n=len(preview["origin_id"])
            for field in pack.files:
                reference=x[:n] if field=="seq" else pack[field][:n]
                np.testing.assert_array_equal(preview[field],reference)
            pd.testing.assert_frame_equal(pd.read_parquet(folder/"meta.parquet"),m.iloc[:n].reset_index(drop=True))
        stages[name]=n
    receipts=pd.read_csv(HERE/"break_oof_weeks.csv")
    X=rows[groups["CT"]].to_numpy(np.float32); checks=0
    y=pack["y_break"]; out=[]
    with threadpool_limits(2):
        for rec in receipts.itertuples():
            start=rec.test_start_idx; stop=rec.test_stop
            q=p[start:stop]
            if rec.scored==0:
                assert np.isnan(q).all()
                continue
            model=joblib.load(HERE/"break_models"/(rec.test_start+".joblib"))
            scores=model.predict_proba(X[start:stop])[:,1].astype(np.float32)
            np.testing.assert_array_equal(q,scores)
            train=rows.iloc[:rec.train_stop]
            if len(train):
                assert train.entry_ns.max()+30*MIN < rows.signal_ns.iat[start]
                assert max(train[f"maturity_{h}_ns"].max() for h in HORIZONS)<rows.signal_ns.iat[start]
                assert train.label_available_ns.max()==rec.max_train_label_ns
                assert train.label_available_ns.max()<rows.signal_ns.iat[start]
            checks+=len(q)
            if rec.fold_id<0: continue
            segment=rows.iloc[start:stop]
            for key,positions in [("all",np.arange(len(segment))),*segment.groupby(["scale","family"]).indices.items()]:
                yi=y[start:stop][positions]; known=np.isfinite(yi); preds=q[positions][known]; yi=yi[known]
                if not len(yi): continue
                fit=train
                if isinstance(key,tuple):
                    fit=train[(train.scale==key[0])&(train.family==key[1])]
                rate=fit.exit_reason[fit.follow.notna()].eq("reverse").mean()
                out.append(dict(fold=rec.fold_id,date=rec.test_start,base=str(key),n=len(yi),
                           auc=roc_auc_score(yi,preds) if np.unique(yi).size>1 else np.nan,obs=yi.mean(),
                           mean_p=preds.mean(),brier=brier_score_loss(yi,preds),prior_rate=rate,
                           brier_prior=np.mean((yi-rate)**2)))
    tests=m.fold_id.ge(0).to_numpy()
    scores=pd.DataFrame(out)
    scores.to_csv(HERE/"break_skill.csv",index=False)
    full=m.available_history_minutes.eq(STEPS)
    proof=dict(rows=len(m),folds=len(folds),initial_month=int((~tests).sum()),outer_predictions=int(tests.sum()),
               asof_scalar_prefix_examples=len(ids),native_minutes_available=int(len(minutes)),
               adjacent_minute_open_equals_previous_close=int(adjacent.sum()),
               bit_identical_staged_prefixes=stages,
               oof_bit_exact_rows=checks,unavailable_initial_break=int(np.isnan(p).sum()),
               complete_sixty_minutes=int(full.sum()),no_history=int(m.available_history_minutes.eq(0).sum()),
               latest_observed_physical_age_median_s=float(m.physical_age_s.median()),
               latest_observed_publication_age_median_s=float(m.publication_age_s.median()),
               latest_observed_physical_age_max_s=float(m.physical_age_s.max()),
               fold_coverage_unique_rows=bool(m.loc[tests,"origin_id"].is_unique),
               break_pooled_outer_auc=float(roc_auc_score(y[tests & np.isfinite(y)],p[tests & np.isfinite(y)])),
               break_pooled_outer_brier=float(brier_score_loss(y[tests & np.isfinite(y)],p[tests & np.isfinite(y)])),
               hashes={k:sha(HERE/k) for k in ["arrays.npz","folds.json","meta.parquet","schema.json","break_oof_weeks.csv"]})
    (HERE/"verification.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(json.dumps(proof,indent=2))


if __name__=="__main__": main()
