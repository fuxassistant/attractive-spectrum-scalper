"""Weekly policy for postponing a still-valid entry and attribution to saved vs forgone trades."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate
from ledger import fixed_queue


def main():
    data=RUN/"data"
    meta=pd.read_parquet(data/"meta.parquet")
    arr=np.load(data/"arrays.npz")
    np.testing.assert_array_equal(meta.origin_id,arr["origin_id"])
    meta["p_aux"]=arr["p_break"]
    static=arr["static"]
    fields=json.loads((data/"schema.json").read_text())["static_names"]
    extra=["x_speed","x_previous_run","x_effort_change","x_late_flow","x_contracts_per_dollar","x_position",
           "o_day_vwap_dist","x_prior_trend","c_session_america","c_session_london_america"]
    for col in extra: meta[col]=static[:,fields.index(col)]
    z=meta.merge(pd.read_parquet(HERE/"outcomes.parquet"),on="origin_id",validate="one_to_one")
    z["base"]=z.scale.astype(str)+z.family
    z["confirm"]=z.family.str[-1].astype(int)
    z["priority"]=3-z.confirm+2*z.scale.eq(2).astype(int)
    folds=json.loads((data/"folds.json").read_text())
    out=[]
    with threadpool_limits(1):
        for f in folds:
            tr=z.iloc[:f["train_stop"]]
            ev=z.iloc[f["test_start_idx"]:f["test_stop"]].copy()
            hist=tr.groupby("base").p_aux.median()
            ev["high"]=ev.p_aux.gt(ev.base.map(hist))
            assert tr[["end0","end10","end30"]].max().max()<ev.signal_ns.min()
            for model,cols in [("risk",["p_aux","scale","confirm","side"]),
                      ("ctx",["p_aux","scale","confirm","side","x_spread",*extra]),
                      ("ctx_norisk",["scale","confirm","side","x_spread",*extra])]:
                scores=np.zeros((len(ev),3))
                for i,delay in enumerate([10,30],1):
                    ok=tr.dropna(subset=["follow0",f"follow{delay}"])
                    delta=ok[f"follow{delay}"]-ok.follow0
                    w=1/ok.groupby(["date","base"]).origin_id.transform("count")
                    reg=HistGradientBoostingRegressor(max_iter=35,max_leaf_nodes=7,
                         min_samples_leaf=60,l2_regularization=9.,early_stopping=False,random_state=119)
                    reg.fit(ok[cols],delta.clip(-15,15),sample_weight=w/w.mean())
                    scores[:,i]=reg.predict(ev[cols])
                ev[model]=np.argmax(scores,axis=1)
            out.append(ev)
            if f["fold_id"]%14==0:print("wait model",f["fold_id"],flush=True)
    z=pd.concat(out,ignore_index=True)
    z["reserve"]=z[["end0","end10","end30"]].max(axis=1)
    complete=z[["end0","end10","end30"]].ge(0).all(axis=1)
    z.loc[~complete,"reserve"]=z.loc[~complete,"signal_ns"]+901*10**9
    z=z.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    z["common"]=fixed_queue(z.assign(exit_ns=z.reserve))
    z.to_parquet(HERE/"weekly.parquet",index=False)
    g=z[z.common].copy()
    rows=[]
    rules={"original":np.zeros(len(g),int),"wait10":np.ones(len(g),int),"wait30":np.full(len(g),2),
           "high_wait10":g.high.to_numpy(dtype=int),"high_wait30":2*g.high.to_numpy(dtype=int),
           **{x:g[x].to_numpy() for x in ["risk","ctx","ctx_norisk"]}}
    for name,which in rules.items():
        h=g.copy().reset_index(drop=True)
        vals=h[["follow0","follow10","follow30"]].to_numpy()
        fills=h[["entered0","entered10","entered30"]].to_numpy()
        ir=np.arange(len(h))
        h["delay"]=np.array([0,10,30])[which]
        h["cash"]=vals[ir,which];h["fill"]=fills[ir,which]
        h["paired"]=h.follow0.notna() & h.cash.notna()
        # Compare all policies and arbitrary delay timing on one support.
        common_known=np.isfinite(vals).all(axis=1)
        observed=h[common_known].copy()
        group=observed.groupby(["date","base","session_bucket","side"])
        random=np.zeros(len(observed))
        for i,delay in enumerate([0,10,30]):
            observed["tmp"]=observed.delay.eq(delay)
            rate=observed.groupby(["date","base","session_bucket","side"]).tmp.transform("mean")
            random+=rate.to_numpy()*observed[f"follow{delay}"].to_numpy()
        h["random"]=np.nan
        h.loc[common_known,"random"]=random
        for period,s in [("all",h),*h.groupby("fold_id")]:
            pair=s[s.paired];chosen=pair[pair.delay.gt(0)]
            cancelled=chosen[chosen["fill"].eq(0)];traded=chosen[chosen["fill"].eq(1)]
            allk=pair[pair.random.notna()]
            weekly=allk.groupby("fold_id")[["cash","random"]].sum()
            lo,hi=evaluate.ci(weekly.cash-weekly.random)
            rows.append(dict(period=period,policy=name,slots=len(s),known_pairs=len(pair),known_all=len(allk),
                active=pair["fill"].sum(),wait10=pair.delay.eq(10).sum(),wait30=pair.delay.eq(30).sum(),
                cancelled=len(cancelled),net=pair.cash.sum(),base=pair.follow0.sum(),delta=(pair.cash-pair.follow0).sum(),
                saved_loss=-cancelled.follow0.clip(upper=0).sum(),forgone_profit=cancelled.follow0.clip(lower=0).sum(),
                noncancel_gain=(traded.cash-traded.follow0).sum(),known_net_all=allk.cash.sum(),matched_random=allk.random.sum(),
                timing_advantage=(allk.cash-allk.random).sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(HERE/"summary.csv",index=False)
    print("done",len(g),len(rows),flush=True)


if __name__=="__main__": main()
