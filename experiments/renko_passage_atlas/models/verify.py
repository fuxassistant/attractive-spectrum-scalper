"""Independently reconcile the two money clocks, final weights and chronological cutoffs."""
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from evaluate import load
from train import OUT, OBS_NS, matrix


def main():
    d,models=load()
    accounts=pd.read_csv(OUT/"accounts.csv").set_index("policy")
    ledger=pd.read_parquet(OUT/"ledger.parquet")
    meta_forecasts=pd.read_parquet(OUT/"meta_predictions.parquet")
    n=0
    for name,summary in accounts.iterrows():
        free=-1
        ids=[]
        net=[]
        if name=="wait": requests=np.zeros(len(d),int)
        elif name=="mechanic": requests=d.side.to_numpy()
        elif name=="long": requests=np.ones(len(d),int)
        elif name=="short": requests=-np.ones(len(d),int)
        elif name.startswith("meta_"):
            expected=meta_forecasts.loc[meta_forecasts.model.eq(name)].set_index("origin_id").reindex(d.origin_id)
            requests=np.select([expected.expected_long.gt(expected.expected_short) & expected.expected_long.gt(0),
                                expected.expected_short.ge(expected.expected_long) & expected.expected_short.gt(0)],
                               [1,-1],default=0)
        else:
            p=models[name].p_first.to_numpy()
            requests=np.select([p>.55,p<.45],[1,-1],default=0)
        for i in np.flatnonzero(requests):
            if d.signal_ns.iat[i]<free:
                continue
            is_long=requests[i]==1
            exit_ns=d.long_exit_ns.iat[i] if is_long else d.short_exit_ns.iat[i]
            free=exit_ns if exit_ns>=0 else d.entry_ns.iat[i]+900_100_000_000
            ids.append(d.origin_id.iat[i])
            net.append(d.long_cash.iat[i] if is_long else d.short_cash.iat[i])
        expected=ledger[ledger.policy==name]
        np.testing.assert_array_equal(expected.origin_id,ids)
        np.testing.assert_allclose(expected.cash,net)
        np.testing.assert_allclose(np.nansum(net),summary.cash,atol=1e-7)
        assert len(net)==summary.admitted and np.isnan(net).sum()==summary.unknown
        n+=len(net)
    m,x,groups,ys=matrix(True)
    cuts=pd.read_csv(OUT/"cuts.csv")
    for fold in range(44):
        cut=m.loc[m.fold_id==fold,"signal_ns"].min()
        past=(m.fold_id<fold)&(m.entry_ns+OBS_NS<cut)&(m.entry_ns>=0)
        check=cuts[cuts.fold==fold]
        assert len(check)==6 and (check.cut==cut).all() and (check.latest_label<cut).all()
        for j,head in enumerate(["long","short","first"]):
            assert (check["train_"+head]==np.isfinite(ys[past,j]).sum()).all()
    tail=m.fold_id.eq(43)
    for name in groups:
        cols,clfs=joblib.load(OUT/f"{name}.joblib")
        reference=models[name].set_index("origin_id").loc[m.loc[tail,"origin_id"],["p_long","p_short","p_first"]]
        result=np.column_stack([clf.predict_proba(x.loc[tail,cols].to_numpy())[:,1] for clf in clfs])
        np.testing.assert_allclose(reference,result,atol=1e-9)
    receipt=dict(reconciled_accounts=len(accounts),reconciled_trades=n,verified_week_cutoffs=44,
                 forecast_heads_verified=12,final_origins=int(tail.sum()))
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
