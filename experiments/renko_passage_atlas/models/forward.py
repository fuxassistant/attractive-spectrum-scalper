"""Score the frozen August weights on the later causal-parent replay."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate import account, target, load, metaplayer
from train import BASE, OUT, HEADS


def main():
    source=BASE/"forward"
    folder=OUT/"forward"
    folder.mkdir(exist_ok=True)
    parent=pd.read_parquet(source/"parent.parquet")
    levels=pd.read_parquet(source/"map_features.parquet")
    paths=pd.read_parquet(source/"paths.parquet")
    identity="origin_id"
    d=parent.merge(levels[[identity,*[c for c in levels if c not in parent]]],on=identity,validate="one_to_one")
    d=d.merge(paths[[identity,*[c for c in paths if c not in d]]],on=identity,validate="one_to_one")
    assert len(d)==len(paths)==len(parent) and len(d)>0
    if "priority" not in d:
        priorities={(5.,"trend3"):0,(5.,"trend2"):1,(2.,"trend3"):2,(2.,"trend2"):3}
        d["priority"]=[priorities[(s,f)] for s,f in zip(d.scale,d.family)]
    d=d.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    receipts=json.loads((OUT/"training.json").read_text())
    assert d.date.astype(str).min()>"2026-09-01"
    results,all_predictions,scores=[],[],{}
    for model in ["base","reversal","timing","map"]:
        features,clfs=joblib.load(OUT/f"{model}.joblib")
        assert features==receipts["groups"][model]
        x=d[features].astype("float32").replace([np.inf,-np.inf],np.nan).to_numpy()
        raw=np.column_stack([clf.predict_proba(x)[:,1] for clf in clfs])
        scores[model]=raw
        rows=d[["origin_id","date","signal_ns"]].copy()
        rows["model"]=model
        rows[["p_long","p_short","p_first"]]=raw
        all_predictions.append(rows)
        for j,head in enumerate(HEADS):
            y=target(d,head);known=np.isfinite(y)
            results.append(dict(model=model,head=head,n=known.sum(),rate=y[known].mean(),p_mean=raw[known,j].mean(),
                                auc=roc_auc_score(y[known],raw[known,j]) if len(np.unique(y[known]))>1 else np.nan,
                                brier=((raw[known,j]-y[known])**2).mean()))
    pd.DataFrame(results).to_csv(folder/"skill.csv",index=False)
    pd.concat(all_predictions,ignore_index=True).to_parquet(folder/"predictions.parquet",index=False)
    actions={"hold_cash":np.zeros(len(d),int),"mechanic":d.side,
             "long":np.ones(len(d),int),"short":-np.ones(len(d),int)}
    actions.update({k:np.select([p[:,2]>.55,p[:,2]<.45],[1,-1],default=0) for k,p in scores.items()})
    history, earlier = load()
    keys=["origin_id","fold_id","scale","family","side","entry_ns","signal_ns","long_cash","short_cash"]
    combined=pd.concat([history[keys],d.assign(fold_id=44)[keys]],ignore_index=True)
    ps=["p_long","p_short","p_first"]
    combined_scores=pd.concat([earlier["map"][ps],pd.DataFrame(scores["map"],columns=ps)],ignore_index=True)
    frozen=metaplayer(combined,combined_scores,folds=[44],destination=folder/"meta_predictions.parquet")
    actions.update({name:a[-len(d):] for name,a in frozen.items()})
    trades,summary=[],[]
    def simulate(a):
        a=np.asarray(a)
        mask=account(d.signal_ns.to_numpy(),d.entry_ns.to_numpy(),d.long_exit_ns.to_numpy(),
                     d.short_exit_ns.to_numpy(),a)
        cash=np.where(a==1,d.long_cash,d.short_cash)
        return mask,cash
    for name,a in actions.items():
        a=np.asarray(a);mask,cash=simulate(a)
        trades.append(d.loc[mask,["origin_id","date","signal_ns"]].assign(policy=name,action=a[mask],cash=cash[mask]))
        summary.append(dict(policy=name,requests=np.count_nonzero(a),admitted=mask.sum(),
                            known=np.isfinite(cash[mask]).sum(),unknown=np.isnan(cash[mask]).sum(),
                            cash=np.nansum(cash[mask])))
    random=[]
    a=actions["map"];rng=np.random.default_rng(726)
    groups=list(d.groupby(["date","scale","family","session_bucket"]).indices.values())
    for _ in range(400):
        random_action=a.copy()
        for ids in groups:
            random_action[ids]=rng.permutation(a[ids])
        mask,cash=simulate(random_action)
        random.append(np.nansum(cash[mask]))
    pd.DataFrame(summary).to_csv(folder/"accounts.csv",index=False)
    pd.concat(trades,ignore_index=True).to_parquet(folder/"ledger.parquet",index=False)
    model_net=next(r["cash"] for r in summary if r["policy"]=="map")
    (folder/"receipt.json").write_text(json.dumps(dict(n=len(d),days=int(d.date.nunique()),dates=list(map(str,sorted(d.date.unique()))),
            matched_mean=float(np.mean(random)),map_net=float(model_net),delta=float(model_net-np.mean(random)),
            matched_p=(1+int((np.asarray(random)>=model_net-1e-7).sum()))/(1+len(random))),indent=2))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
