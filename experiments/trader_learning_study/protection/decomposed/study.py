"""Post hoc four-component cash forecast, without changing parent actions or learned thresholds."""
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import FEATURES, OUT as PARENT, session_rule
from policy import ci_totals, SEED, WEEKS

OUT = PARENT / "decomposed"
PARAMS = dict(max_iter=60,max_leaf_nodes=5,learning_rate=.05,min_samples_leaf=20,
              l2_regularization=2.,early_stopping=False,random_state=SEED)
COLS = ["p_loss","p_unchanged","p_gain","avg_loss","avg_gain"]


def fit(x, delta):
    sign = np.sign(delta).astype(int)
    classes = np.unique(sign)
    classifier = HistGradientBoostingClassifier(**PARAMS).fit(x,sign) if len(classes)>1 else int(classes[0])
    sizes = []
    for s in [-1,1]:
        idx = sign==s
        amount = np.abs(delta[idx])
        if len(amount)>=40:
            sizes.append(HistGradientBoostingRegressor(**PARAMS).fit(x[idx],amount))
        else:
            sizes.append(float(amount.mean()) if len(amount) else 0.)
    return dict(classifier=classifier,sizes=sizes)


def predict(bundle,x):
    classifier = bundle["classifier"]
    prob = np.zeros((len(x),3))
    if isinstance(classifier,int):
        prob[:,classifier+1] = 1.
    else:
        prob[:,classifier.classes_+1] = classifier.predict_proba(x)
    size = [np.maximum(model.predict(x),0.) if not isinstance(model,float)
            else np.full(len(x),model) for model in bundle["sizes"]]
    return np.column_stack([prob,*size])


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(PARENT/"decisions.parquet")
    event = d.decision_ns.ge(0).to_numpy()
    paired = d.cash_protect.notna() & d.cash_base.notna()
    delta = (d.cash_protect-d.cash_base).round(8)
    latest = d[["exit_protect","exit_base"]].max(axis=1)
    arr = np.full((len(d),5),np.nan)
    cuts = []
    for week,now in d.groupby("fold_id"):
        cut = now.signal_ns.min()
        train = event & paired & latest.lt(cut) & d.fold_id.lt(week)
        idx = now.index[event[now.index]]
        trained_until = int(latest[train].max()) if train.any() else None
        cuts.append(dict(week=int(week),cut_ns=int(cut),last_mature_ns=trained_until,
                         counts=np.bincount(np.sign(delta[train]).astype(int)+1,minlength=3).tolist()))
        if train.sum()>=50 and len(idx):
            model = fit(d.loc[train,FEATURES],delta[train])
            arr[idx] = predict(model,d.loc[idx,FEATURES])
            if week==d.fold_id.max():
                joblib.dump(model,OUT/"last_fold.joblib")
                np.testing.assert_allclose(predict(joblib.load(OUT/"last_fold.joblib"),d.loc[idx,FEATURES]),arr[idx])
    for j,col in enumerate(COLS):
        d[col]=arr[:,j]
    score = d.p_gain*d.avg_gain-d.p_loss*d.avg_loss
    d["margin"] = score
    d["select"]=score.gt(0)
    model_on = d.select.to_numpy()
    d.to_parquet(OUT/"predictions.parquet",index=False)
    (OUT/"training.json").write_text(json.dumps(cuts,indent=2))
    valid = score.notna().to_numpy()
    np.testing.assert_allclose(arr[valid,:3].sum(axis=1),1.)
    assert all(c["last_mature_ns"] is None or c["last_mature_ns"]<c["cut_ns"] for c in cuts)
    b,p = d.cash_base.to_numpy(),d.cash_protect.to_numpy()
    be,pe = d.exit_base.to_numpy(),d.exit_protect.to_numpy()
    requested = d.context_threshold.ne(0).to_numpy()
    sig = d.signal_ns.to_numpy()
    fold = d.fold_id.to_numpy()
    queue = session_rule.release.queue
    original = queue(sig,be,requested)
    # Fixed reporting cohort even across all null draws: drop a whole date if any
    # requested proposal could have an unknown cash value under either continuation.
    missing_any = requested & (d.cash_base.isna() | d.cash_protect.isna() | d.cash_lock2.isna()).to_numpy()
    fixed_dates = ~d.date.isin(d.date[missing_any]).to_numpy()
    rng = np.random.default_rng(SEED)
    weekly, rows, ledgers, fixed_weekly = {},[],[],{}

    def replay(on, name):
        lock_legacy = name=="always_lock_after_2"
        cash = d.cash_lock2.to_numpy() if lock_legacy else np.where(on,p,b)
        ends = d.exit_lock2.to_numpy() if lock_legacy else np.where(on,pe,be)
        use=queue(sig,ends,requested)
        known=use & np.isfinite(cash)
        week=np.bincount(fold[known],weights=cash[known],minlength=WEEKS)
        assert np.isfinite(cash[use & fixed_dates]).all()
        fweek=np.bincount(fold[use & fixed_dates],weights=cash[use & fixed_dates],minlength=WEEKS)
        equity=np.r_[0.,cash[known].cumsum()]
        common=original & np.isfinite(cash) & np.isfinite(b)
        bad=original & ~np.isfinite(b) | use & ~np.isfinite(cash)
        full=~d.date.isin(d.date[bad]).to_numpy()
        gain=(cash-b)[common]
        record=dict(policy=name,known=int(known.sum()),unknown=int((use & ~known).sum()),
            armed=int((use & on).sum()) if not lock_legacy else None,changed=int((use & (ends!=be)).sum()),
            cash=float(week.sum()),dd=float((np.maximum.accumulate(equity)-equity).max()),
            complete_days=int(d.date[full].nunique()),complete_delta=float(cash[known & full].sum()-b[original & full].sum()),
            fixed_known=int((use & fixed_dates).sum()),fixed_cash=float(fweek.sum()),
            paired_delta=float(gain.sum()),saved=float(gain[gain>0].sum()),forgone=float(-gain[gain<0].sum()))
        if name!="random":
            rows.append(record)
            weekly[name]=week
            fixed_weekly[name]=fweek
            ledgers.append(pd.DataFrame(dict(origin_id=d.origin_id[use],policy=name,arm=on[use] if not lock_legacy else np.nan,
                cash=cash[use],exit_ns=ends[use])))
            busy=np.where(ends[use]>=0,ends[use],sig[use]+901_000_000_000)
            assert (sig[use][1:]>=busy[:-1]).all()
        return record,week,fweek

    zero=np.zeros(len(d),bool)
    for name,on in [("original",zero),("always_lock_after_2",zero),("always_pullback",event),
                    ("direct",d.arm.to_numpy()),("decomposed",model_on)]:
        replay(on,name)
    np.testing.assert_allclose([weekly["original"].sum(),weekly["direct"].sum()],[293.3,54.2])
    groups=[g.index.to_numpy() for _,g in d[event & requested].groupby(["fold_id","session_bucket"])]
    random_weeks, random_records, random_fixed=[],[],[]
    for _ in range(1000):
        on=zero.copy()
        for idx in groups:
            on[idx]=rng.permutation(model_on[idx])
        assert on.sum()==(requested & model_on).sum()
        record,week,fweek=replay(on,"random")
        random_records.append(record)
        random_weeks.append(week)
        random_fixed.append(fweek)
    random=pd.DataFrame(random_records)
    random.to_csv(OUT/"random.csv",index=False)
    weekly["matched_random_mean"]=np.mean(random_weeks,axis=0)
    fixed_weekly["matched_random_mean"]=np.mean(random_fixed,axis=0)
    pd.DataFrame(weekly).rename_axis("week").to_csv(OUT/"weekly.csv")
    pd.DataFrame(fixed_weekly).rename_axis("week").to_csv(OUT/"fixed_complete_weekly.csv")
    pd.DataFrame(rows).to_csv(OUT/"accounts.csv",index=False)
    pd.concat(ledgers).to_parquet(OUT/"ledger.parquet",index=False)
    diagnostics=[]
    for arm, g in d[valid & paired].groupby("select"):
        actual=(g.cash_protect-g.cash_base).round(8)
        diagnostics.append(dict(arm=arm,n=len(g),p_gain=g.p_gain.mean(),actual_gain_rate=actual.gt(0).mean(),
            p_loss=g.p_loss.mean(),actual_loss_rate=actual.lt(0).mean(),
            forecast_gains=(g.p_gain*g.avg_gain).mean(),actual_gains=actual.clip(lower=0).mean(),
            forecast_losses=(g.p_loss*g.avg_loss).mean(),actual_losses=-actual.clip(upper=0).mean(),
            forecast_margin=g.margin.mean(),actual=actual.mean()))
    pd.DataFrame(diagnostics).to_csv(OUT/"calibration.csv",index=False)
    comps={}
    for k,w in weekly.items():
        if k!="decomposed":
            dif=weekly["decomposed"]-w
            comps[k]=dict(delta=float(dif.sum()),ci=ci_totals(dif,rng),
                          without_best=float(dif.sum()-dif.max()),wins=int((dif>1e-7).sum()),losses=int((dif< -1e-7).sum()))
    fixed_comps={}
    for k,w in fixed_weekly.items():
        if k!="decomposed":
            dif=fixed_weekly["decomposed"]-w
            fixed_comps[k]=dict(delta=float(dif.sum()),ci=ci_totals(dif,rng),without_best=float(dif.sum()-dif.max()))
    receipt=dict(seen_folds=len(cuts),predicted=int(valid.sum()),comp=comps,
             random_p=(1+int((random.cash>=weekly["decomposed"].sum()).sum()))/(1+len(random)),
             random_net_interval=np.quantile(random.cash,[.025,.975]).tolist(),
             random_used_interval=np.quantile(random.armed,[.025,.975]).tolist(),
             fixed_dates=int(d.date[fixed_dates].nunique()),fixed_comparisons=fixed_comps,
             fixed_random_p=(1+int((random.fixed_cash>=fixed_weekly["decomposed"].sum()).sum()))/(1+len(random)),
             final_fold_reload=True,baseline_reconciled=True)
    (OUT/"results.json").write_text(json.dumps(receipt,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
