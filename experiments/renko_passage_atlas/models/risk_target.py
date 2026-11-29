"""Exploratory teacher: can a move in the proposed direction reach its target before its stop?"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from evaluate import account, block_indices, load
from train import BASE, OUT, SETTINGS, matrix


def main():
    meta,x,sets,_=matrix(True)
    path=pd.read_parquet(BASE/"paths.parquet").set_index("origin_id").loc[meta.origin_id]
    side=meta.side.to_numpy()
    reason=np.where(side==1,path.long_reason,path.short_reason)
    cash=np.where(side==1,path.long_cash,path.short_cash)
    cuts=meta.entry_ns.to_numpy()+900_100_000_000
    fold=meta.fold_id.to_numpy()
    rows=[]
    for week in range(44):
        current=fold==week
        t0=int(meta.signal_ns[current].min())
        past=(fold<week)&(cuts<t0)&np.isfinite(cash)
        assert cuts[past].max()<t0
        classes=np.array([-1,0,1])
        mean_cash=np.array([cash[past & (reason==k)].mean() for k in classes])
        model=HistGradientBoostingClassifier(**SETTINGS).fit(x.loc[past,sets["map"]],reason[past])
        np.testing.assert_array_equal(model.classes_,classes)
        p=model.predict_proba(x.loc[current,sets["map"]])
        rows.append(pd.DataFrame(dict(origin_id=meta.loc[current,"origin_id"], expected=p@mean_cash,
                                      p_win=p[:,2],observed_reason=reason[current],
                                      fit_mature=int(past.sum()),max_mature_ns=int(cuts[past].max()))))
    pred=pd.concat(rows,ignore_index=True)
    d,models=load()
    d=d.merge(pred,on="origin_id",validate="one_to_one",sort=False)
    assert d.signal_ns.is_monotonic_increasing and len(d)==44200
    mask=np.isfinite(np.where(d.side==1,d.long_cash,d.short_cash))
    cmp=models["map"].set_index("origin_id").loc[d.origin_id]
    forecast=np.where(d.side==1,cmp.p_long,cmp.p_short)
    y=d.observed_reason.to_numpy()[mask]==1
    summary=dict(n_known=int(mask.sum()),take_rate=float(y.mean()),
                 auc_before_stop=roc_auc_score(y,d.p_win[mask]),
                 auc_unrestricted_reach_for_same_target=roc_auc_score(y,forecast[mask]),
                 brier_before_stop=float(np.mean((d.p_win[mask]-y)**2)))
    signal,entry,le,se=[d[c].to_numpy() for c in ["signal_ns","entry_ns","long_exit_ns","short_exit_ns"]]
    known_cash=np.where(d.side==1,d.long_cash,d.short_cash)
    def simulate(admit):
        chosen=account(signal,entry,le,se,np.where(admit,d.side,0))
        known=chosen & np.isfinite(known_cash)
        w=np.bincount(d.fold_id.to_numpy()[known],weights=known_cash[known],minlength=44)
        return chosen,known,w
    allowed=d.expected.gt(0).to_numpy()
    selected,known,weekly=simulate(allowed)
    groups=list(d.groupby(["fold_id","scale","family","side","session_bucket"]).indices.values())
    rng=np.random.default_rng(812)
    random=[]
    for _ in range(400):
        shuffled=allowed.copy()
        for indices in groups:
            shuffled[indices]=rng.permutation(allowed[indices])
        random.append(simulate(shuffled)[2])
    random=np.array(random)
    diff=weekly-random.mean(axis=0)
    summary.update(requested=int(allowed.sum()),known=int(known.sum()),unknown=int((selected&~known).sum()),
                   known_cash=float(weekly.sum()),paired_to_random=float(diff.sum()),
                   interval=np.quantile(diff[block_indices()].sum(axis=1),[.025,.975]).tolist())
    dest=OUT/"risk_target"
    dest.mkdir(exist_ok=True)
    d[["origin_id","fold_id","p_win","expected","fit_mature","max_mature_ns"]].assign(
        selected=selected,cash=np.where(selected,known_cash,np.nan)).to_parquet(dest/"predictions.parquet",index=False)
    (dest/"receipt.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
