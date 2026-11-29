"""One policy improvement against all-HOLD, including the value of freed capacity."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from account import Replay, interval
from model import FULL, PARAMS, MATURITY_NS, OUT


DEST = OUT/"opportunity"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.renko_passage_atlas.paths import archive


def label_day(day):
    """The two deterministic HOLD chains meet at the first shared admission."""
    r=Replay(day)
    n=len(day)
    hc=r.signal.searchsorted(r.hold_end,"left")
    cc=r.signal.searchsorted(r.close_end,"left")
    rows=[]
    verified=0
    for i in np.flatnonzero(r.eligible):
        p,q=int(cc[i]),int(hc[i])
        direct=r.close_cash[i]-r.hold_cash[i]
        added,removed=[],[]
        while p!=q:
            if p<q:
                added.append(p)
                p=int(hc[p])
            else:
                removed.append(q)
                q=int(hc[q])
        later=r.hold_cash[added].sum()-r.hold_cash[removed].sum()
        value=direct+later
        # Independent chronological scan of both alternative ledgers and cancellation by ID.
        if i%23==0:
            def chronological(free):
                picks=[]
                for j in range(i+1,n):
                    if r.signal[j]>=free:
                        picks.append(j)
                        free=r.hold_end[j]
                return set(picks)
            a,b=chronological(r.close_end[i]),chronological(r.hold_end[i])
            assert a-b==set(added) and b-a==set(removed)
            independent=direct+sum(r.hold_cash[j] for j in sorted(a-b))-sum(r.hold_cash[j] for j in sorted(b-a))
            np.testing.assert_allclose(value,independent,equal_nan=True,atol=1e-8)
            verified+=1
        rows.append(dict(origin_id=day.origin_id.iat[i],value=value,direct=direct,later=later,
                         added=len(added),removed=len(removed),common_origin=day.origin_id.iat[p] if p<n else -1))
    return rows,verified


def make_labels(df):
    rows=[]
    verified=0
    for _,subset in df.groupby("date",sort=True):
        rec,n=label_day(subset)
        rows.extend(rec)
        verified+=n
    return pd.DataFrame(rows),verified


def score(history, current, fold):
    test=current[current.eligible]
    cutoff=current.signal_ns.min()
    fit=history[(history.fold_id<fold)&history.value.notna()&(history.session_final<cutoff)]
    assert (fit.session_final<cutoff).all()
    model=HistGradientBoostingRegressor(**PARAMS).fit(fit[FULL],fit.value)
    means=np.full(len(test),fit.value.mean())
    forecasts=pd.DataFrame(dict(origin_id=test.origin_id,score=model.predict(test[FULL]),prior=means,
                                train_n=len(fit),last_day_closed_ns=int(fit.session_final.max())))
    return forecasts


def simulate(frame, forward):
    replay=Replay(frame)
    flag=frame.score.to_numpy()>0
    baseline=replay.simulate(np.zeros(len(flag),bool))
    performed=replay.simulate(flag,check=True)
    datefold=frame.groupby("date",sort=True).fold_id.first().to_numpy()
    eligible=frame.eligible.to_numpy()
    keys=["date" if forward else "fold_id","side","scale","family","session_bucket"]
    groups=frame[eligible].groupby(keys,dropna=False).groups.values()
    groups=[np.asarray(ids) for ids in groups if flag[np.asarray(ids)].any() and not flag[np.asarray(ids)].all()]
    shuffled, missing=[],[]
    rng=np.random.default_rng(7777 if forward else 7776)
    for _ in range(400):
        random=flag.copy()
        for ix in groups:
            random[ix]=rng.permutation(flag[ix])
        _,_,cash,unk=replay.simulate(random)
        shuffled.append(cash)
        missing.append(unk)
    sh=np.array(shuffled)
    miss=np.array(missing)
    rows={}
    for name,mask in [("hold",np.zeros(len(flag),bool)),("prior",frame.prior.to_numpy()>0),("full",flag),
                      ("close_all",eligible)]:
        res=replay.simulate(mask,check=True)
        metrics,_=replay.record(name,mask,"forward" if forward else "weekly",res)
        rows[name]=metrics
    pick,cash,net,unk=performed
    _,_,base,base_unk=baseline
    clean=(unk==0)&(base_unk==0)
    common=clean&~miss.any(axis=0)
    null=sh.mean(0)
    def compare(ref,valid):
        delta=net-ref
        lo,hi=interval(delta,valid,datefold,forward)
        return dict(dates=int(valid.sum()),ours=float(net[valid].sum()),reference=float(ref[valid].sum()),
                    delta=float(delta[valid].sum()),interval=[float(lo),float(hi)])
    rows["vs_hold_complete"]=compare(base,clean)
    rows["vs_random_complete"]=compare(null,common)
    rows["vs_hold_same_random_dates"]=compare(base,common)
    rows["random_p_same_dates"]=(1+int((sh[:,common].sum(1)>=net[common].sum()-1e-8).sum()))/401
    rows["null_known_cash"]=float(null.sum())
    rows["null_unknown"]=float(miss.sum(1).mean())
    rows["vs_random_known_delta"]=float(net.sum()-null.sum())
    # Performance difference lemma in deterministic sequential replay: on complete dates
    # the sum of baseline advantages along actual CLOSE decisions telescopes exactly.
    chosen=pick & flag
    labelled=chosen & frame.value.notna().to_numpy()
    unlabelled=np.bincount(replay.dates[chosen & ~labelled],minlength=replay.n_dates)
    audited=clean & (unlabelled==0)
    attributed=np.bincount(replay.dates[labelled],weights=frame.value.to_numpy()[labelled],minlength=replay.n_dates)
    np.testing.assert_allclose(attributed[audited],(net-base)[audited],atol=1e-8)
    rows["telescoping_days"]=int(audited.sum())
    return rows


def main():
    DEST.mkdir(exist_ok=True)
    assert not set(FULL).intersection(["value","direct","later","added","removed","common_origin"])
    hist=pd.read_parquet(OUT/"origins.parquet")
    forward=pd.read_parquet(OUT/"forward.parquet")
    checks=[]
    parts=[]
    for data in [hist,forward]:
        data=data.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
        labels,n=make_labels(data)
        checks.append(n)
        data=data.merge(labels,how="left",on="origin_id",validate="one_to_one")
        ends={d:archive.session_hours.session_bounds_ns(d)[1] for d in data.date.unique()}
        last=(data.entry_ns+MATURITY_NS).groupby(data.date).max()
        data["session_final"]=np.maximum(data.date.map(ends),data.date.map(last))
        assert (data.groupby("date").signal_ns.min().iloc[1:].to_numpy() >
                data.groupby("date").session_final.max().iloc[:-1].to_numpy()-1).all()
        parts.append(data)
    hist,forward=parts
    scores=[]
    for fold in range(45):
        test=forward if fold==44 else hist[hist.fold_id==fold]
        pred=score(hist,test,fold)
        if fold==44:
            f_pred=pred
        else:
            scores.append(pred)
    result={"direct_brute_checks":checks}
    quantiles=[]
    for period,df,pred in [("weekly",hist[hist.fold_id>=0],pd.concat(scores)),
                           ("forward",forward,f_pred)]:
        df=df.merge(pred,on="origin_id",how="left",validate="one_to_one").reset_index(drop=True)
        assert df.score.notna().equals(df.eligible)
        df[["origin_id","date","fold_id","score","prior","train_n","last_day_closed_ns","value","direct",
            "later","added","removed","common_origin"]].to_parquet(DEST/f"{period}.parquet",index=False)
        eligible=df[df.eligible]
        known=eligible[eligible.value.notna()].copy()
        q=np.minimum(np.ceil(known.groupby("fold_id").score.rank(pct=True,method="average")*4),4)
        for k,g in known.groupby(q):
            quantiles.append(dict(period=period,quartile=int(k),n=len(g),predicted=g.score.mean(),realized=g.value.mean()))
        accounts=simulate(df,period=="forward")
        divergent=(eligible.added+eligible.removed)>0
        counts=(eligible.added+eligible.removed)[divergent]
        summary=dict(eligible=len(eligible),paired=len(known),divergent_fraction=float(divergent.mean()),
                     divergent_median_trades=float(counts.median()), divergent_p90_trades=float(counts.quantile(.9)),
                     direct=float(known.direct.mean()),later=float(known.later.mean()),mean=float(known.value.mean()),
                     prior=float(known.prior.mean()),rho=float(spearmanr(known.value,known.score).statistic),
                     score_min=float(known.score.min()),score_max=float(known.score.max()),
                     mse=float(np.square(known.value-known.score).mean()),baseline_mse=float(np.square(known.value-known.prior).mean()),
                     future_queue_fields_in_features=False)
        result[period]=dict(summary=summary,accounts=accounts)
        print(period,summary,accounts["full"],flush=True)
    pd.DataFrame(quantiles).to_csv(DEST/"quartiles.csv",index=False)
    (DEST/"receipt.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
