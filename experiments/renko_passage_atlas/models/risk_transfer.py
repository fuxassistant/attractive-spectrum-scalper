"""Replay the post hoc TP/SL outcome head with frozen August weights and common-date nulls."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate import account, block_indices, load
from train import BASE, OUT, SETTINGS, matrix

DEST=OUT/"risk_target"


def audit(d, expected, seed, historical):
    n=len(d)
    signal,entry,le,se=[d[c].to_numpy() for c in ["signal_ns","entry_ns","long_exit_ns","short_exit_ns"]]
    side=d.side.to_numpy()
    money=np.where(side==1,d.long_cash,d.short_cash)
    date,dates=pd.factorize(d.date,sort=True)
    strata=["fold_id" if historical else "date","scale","family","side","session_bucket"]
    ids=list(d.groupby(strata).indices.values())
    allowed=np.asarray(expected)>0
    def sim(mask):
        picked=account(signal,entry,le,se,np.where(mask,side,0))
        known=picked & np.isfinite(money)
        unk=np.bincount(date[picked & ~known],minlength=len(dates))
        net=np.bincount(date[known],weights=money[known],minlength=len(dates))
        return net,unk,int(picked.sum())
    net,unk,total=sim(allowed)
    draws, unks, totals=[],[],[]
    rng=np.random.default_rng(seed)
    for _ in range(400):
        shuffled=allowed.copy()
        for ii in ids:
            shuffled[ii]=rng.permutation(allowed[ii])
        a,b,c=sim(shuffled)
        draws.append(a);unks.append(b);totals.append(c)
    draws=np.array(draws);unks=np.array(unks)
    clean=(unk==0)&(unks.sum(0)==0)
    diff=net-draws.mean(0)
    paired_clean=[]
    for a,b in zip(draws,unks):
        valid=(unk==0)&(b==0)
        paired_clean.append((net[valid]-a[valid]).sum())
    result=dict(offers=n,requested=int(allowed.sum()),admitted=total,known=int(total-unk.sum()),
                unknown=int(unk.sum()),observed_cash=float(net.sum()),random_mean_cash=float(draws.mean(0).sum()),
                delta_to_random=float(diff.sum()),random_mean_admitted=float(np.mean(totals)),
                random_mean_unknown=float(unks.sum(1).mean()),model_unknown_rate=float(unk.sum()/max(1,total)),
                random_unknown_rate=float(unks.sum()/sum(totals)) if sum(totals) else 0.,
                random_p=(1+int((draws.sum(1)>=net.sum()-1e-8).sum()))/(1+len(draws)),
                fixed_dates=int(clean.sum()),all_dates=len(dates),fixed_cash=float(net[clean].sum()),
                fixed_random_mean=float(draws[:,clean].mean(0).sum()),fixed_delta=float(diff[clean].sum()),
                fixed_random_p=(1+int((draws[:,clean].sum(1)>=net[clean].sum()-1e-8).sum()))/(1+len(draws)),
                pair_specific_clean_mean_delta=float(np.mean(paired_clean)),
                unobserved_proposal_cash_rate_when_requested=float((~np.isfinite(money[allowed])).mean()) if allowed.any() else None,
                unobserved_proposal_cash_rate_when_rejected=float((~np.isfinite(money[~allowed])).mean()))
    if historical:
        weeks=d.groupby("date",sort=True).fold_id.first().to_numpy()
        fixed_week=np.bincount(weeks,weights=np.where(clean,diff,0.),minlength=44)
        result["fixed_interval"]=np.quantile(fixed_week[block_indices()].sum(1),[.025,.975]).tolist()
    return result


def main():
    meta,x,sets,_=matrix(True)
    p=pd.read_parquet(BASE/"paths.parquet").set_index("origin_id").loc[meta.origin_id]
    cash=np.where(meta.side==1,p.long_cash,p.short_cash)
    reason=np.where(meta.side==1,p.long_reason,p.short_reason)
    t0=meta.loc[meta.fold_id==43,"signal_ns"].min()
    maturity=meta.entry_ns.to_numpy()+900_100_000_000
    past=(meta.fold_id<43)&(maturity<t0)&np.isfinite(cash)
    clf=HistGradientBoostingClassifier(**SETTINGS).fit(x.loc[past,sets["map"]],reason[past])
    mean=np.array([cash[past&(reason==k)].mean() for k in clf.classes_])
    pp=clf.predict_proba(x.loc[meta.fold_id.eq(43),sets["map"]])
    archived=pd.read_parquet(DEST/"predictions.parquet").set_index("origin_id",verify_integrity=True)
    check=archived.loc[meta.loc[meta.fold_id.eq(43),"origin_id"]]
    np.testing.assert_allclose(pp@mean,check.expected,atol=1e-10)
    np.testing.assert_allclose(pp[:,2],check.p_win,atol=1e-10)
    d,_=load()
    baseline=audit(d,archived.loc[d.origin_id,"expected"].to_numpy(),812,True)
    previous=json.loads((DEST/"receipt.json").read_text())
    for name,key in [("observed_cash","known_cash"),("delta_to_random","paired_to_random")]:
        np.testing.assert_allclose(baseline[name],previous[key])
    source=BASE/"forward"
    f=pd.read_parquet(source/"parent.parquet")
    for file in ["map_features","paths"]:
        tab=pd.read_parquet(source/f"{file}.parquet")
        f=f.merge(tab[["origin_id",*[c for c in tab if c not in f]]],on="origin_id",validate="one_to_one")
    if "priority" not in f:
        order={(5.,"trend3"):0,(5.,"trend2"):1,(2.,"trend3"):2,(2.,"trend2"):3}
        f["priority"]=[order[(s,t)] for s,t in zip(f.scale,f.family)]
    f=f.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    probs=clf.predict_proba(f[sets["map"]].astype("float32").replace([np.inf,-np.inf],np.nan))
    exp=probs@mean
    transfer=audit(f,exp,2716,False)
    sidecash=np.where(f.side==1,f.long_cash,f.short_cash)
    target=np.where(f.side==1,f.long_reason,f.short_reason)==1
    known=np.isfinite(sidecash)
    transfer.update(n_labels=int(known.sum()),auc_tp=roc_auc_score(target[known],probs[known,2]),
                    brier_tp=np.mean((target[known]-probs[known,2])**2),observed_tp_rate=target[known].mean(),
                    forecast_tp=probs[known,2].mean(),last_fit_fold=43,verified_oot_predictions=len(check),
                    max_mature_ns=int(maturity[past].max()),freeze_cut_ns=int(t0))
    (DEST/"forward.json").write_text(json.dumps(dict(historical_censor_audit=baseline,transfer=transfer),indent=2))
    f[["origin_id","date","signal_ns"]].assign(p_win=probs[:,2],expected=exp,side=f.side,known_cash=sidecash
                                              ).to_parquet(DEST/"forward_predictions.parquet",index=False)
    print(json.dumps(dict(historical=baseline,transfer=transfer),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
