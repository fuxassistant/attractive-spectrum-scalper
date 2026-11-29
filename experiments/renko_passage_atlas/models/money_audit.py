"""Stress economic comparisons for missing fills, overlap, and fully random direction."""
import json
import numpy as np
import pandas as pd
from evaluate import account, block_indices, load
from train import OUT


def main():
    d,_=load()
    log=pd.read_parquet(OUT/"ledger.parquet")
    rows=[]
    for policy,controls in [("map",["base","timing","wait"]),("meta_map",["meta_mechanic","wait"])]:
        a=log[log.policy==policy]
        for control in controls:
            b=log[log.policy==control]
            bad=set(a.loc[a.cash.isna(),"date"])|set(b.loc[b.cash.isna(),"date"])
            active_a=a[~a.date.isin(bad)]
            active_b=b[~b.date.isin(bad)]
            changes=active_a.groupby("fold_id").cash.sum().reindex(range(44),fill_value=0)
            changes-=active_b.groupby("fold_id").cash.sum().reindex(range(44),fill_value=0)
            lo,hi=np.quantile(changes.to_numpy()[block_indices()].sum(axis=1),[.025,.975])
            rows.append(dict(policy=policy,control=control,complete_days=int(d.date.nunique()-len(bad)),
                             policy_trades=len(active_a),control_trades=len(active_b),
                             net=active_a.cash.sum(),control_net=active_b.cash.sum(),delta=changes.sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"paired_complete_accounts.csv",index=False)
    rng=np.random.default_rng(112734)
    money,unknown=[],[]
    for _ in range(400):
        a=2*rng.integers(0,2,len(d),dtype=np.int64)-1
        admit=account(d.signal_ns.to_numpy(),d.entry_ns.to_numpy(),d.long_exit_ns.to_numpy(),d.short_exit_ns.to_numpy(),a)
        cash=np.where(a==1,d.long_cash,d.short_cash)[admit]
        money.append(np.nansum(cash));unknown.append(np.isnan(cash).sum())
    (OUT/"coin.json").write_text(json.dumps(dict(draws=len(money),always_active=True,mean_known_cash=np.mean(money),
                        random_realizations_p025_p975=np.quantile(money,[.025,.975]).tolist(),
                        mean_unknown=np.mean(unknown)),indent=2))

    # Do not confuse reach with whether an executable TP was reached before the actual stop.
    attr=[]
    for side in ["long","short"]:
        touched=d[f"{side}_state8_15"].eq("HIT")
        reason=d[f"{side}_reason"]
        attr.append(dict(side=side,known_hits=int(touched.sum()),execution_reasons_when_hit=
                         {str(k):int(n) for k,n in reason[touched].value_counts(dropna=False).items()}))
    (OUT/"hit_vs_execution.json").write_text(json.dumps(attr,indent=2))


if __name__=="__main__":
    main()
