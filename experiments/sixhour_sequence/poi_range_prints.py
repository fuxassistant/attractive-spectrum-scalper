"""Test strictly previous prints near both proposed edges against FIFO one-leg risk."""
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .dataset import OUT,RES,ROOT
from .evaluate import select_account,weekly_view


def evidence(trades,stamp,lower,upper):
    ts,price,volume,aggressor=trades
    right=ts.searchsorted(stamp,"left")
    seen=int(ts[right-1]) if right else -1
    out={}
    for minutes in (5,30):
        left=ts.searchsorted(stamp-minutes*60_000_000_000)
        px,v,sg=price[left:right],volume[left:right],aggressor[left:right]
        low=np.abs(px-lower)<=.5000001
        high=np.abs(px-upper)<=.5000001
        lv,hv=v[low].sum(),v[high].sum()
        ld=v[low&(sg==66)].sum()-v[low&(sg==65)].sum()
        hd=v[high&(sg==66)].sum()-v[high&(sg==65)].sum()
        imbalance=(lv-hv)/max(1,lv+hv)
        bounded=lambda a,b: a/max(1,b)
        out.update({f"p{minutes}_{k}":float(z) for k,z in dict(
            volume=np.log1p(v.sum()),edge_volume=np.log1p(lv+hv),
            two_sided=float(bool(lv) and bool(hv)),imbalance=imbalance,magnitude=abs(imbalance),
            count_gap=bounded(abs(low.sum()-high.sum()),low.sum()+high.sum()),
            lower_aggressor=bounded(ld,lv),upper_aggressor=bounded(hd,hv)).items()})
    return seen,out


def build():
    geo=pd.read_parquet(OUT/"poi_range_pairs.parquet").query(
        "stage=='touch' and horizon=='landmark' and method=='market'")
    dates=sorted(geo.day.unique())
    directory=OUT/"range_fifo_days"
    pairs=pd.concat([pd.read_parquet(directory/(d+"_pairs.parquet")) for d in dates],ignore_index=True)
    f=pairs.query("stage=='touch' and horizon=='landmark'").merge(
        geo[["id","day","lower","upper"]],on=["id","day"],validate="one_to_one")
    features=[];checks=0
    for day,g in f.groupby("day"):
        path=ROOT/"data/derived/trades_v1"/(day+".parquet")
        if day>"2026-09-01" or not path.is_file():
            path=RES/"sixhour_forward/inputs/prints"/(day+".parquet")
        raw=pd.read_parquet(path,columns=["ts_recv","price","size","side"])
        cols=[raw[c].to_numpy() for c in raw]
        cols[2]=cols[2].astype(np.int64)
        assert np.all(np.diff(cols[0])>=0)
        for i,r in enumerate(g.itertuples()):
            seen,values=evidence(cols,r.signal,r.lower,r.upper)
            assert seen<r.signal
            if not i:
                keep=cols[0]<r.signal
                assert evidence([c[keep] for c in cols],r.signal,r.lower,r.upper)==(seen,values)
                checks+=1
            features.append(dict(id=r.id,last_print=seen,**values))
    f=f.merge(pd.DataFrame(features),on="id",validate="one_to_one")
    f["minutes"]=np.log1p((f.expiry-f.signal)/60e9)
    f["week"]=pd.to_datetime(f.day).dt.to_period("W-SUN")
    return f,checks


def numbers(days):
    w=weekly_view(days)
    known=w[w.full_calendar].cash.dropna()
    return dict(days=int(days.cash.count()),cash=float(days.cash.sum()),weeks=len(known),
        week_median=float(known.median()),positive=int(known.gt(1.e-8).sum()),
        orders=int(days.orders.sum()),day_orders=float(days.orders.median()))


def run(source="prints"):
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    if source=="prints":
        f,checks=build()
        extras=[c for c in f if c.startswith(("p5_","p30_"))]
        audit=dict(suffix_deleted_checks=checks)
    else:
        f=pd.read_parquet(OUT/"poi_range_depth_all.parquet")
        f["minutes"]=np.log1p((f.expiry-f.signal)/60e9)
        f["week"]=pd.to_datetime(f.day).dt.to_period("W-SUN")
        f["log_bid"]=np.log1p(f.bid_queue)
        f["log_ask"]=np.log1p(f.ask_queue)
        f["balance"]=(f.bid_queue-f.ask_queue)/np.maximum(1,f.bid_queue+f.ask_queue)
        extras=["log_bid","log_ask","balance","asymmetry"]
        audit=dict(raw_feature_receipt="poi_range_depth_all_verification.json")
    extended="clock_"+source
    prefix="poi_range_"+("prints" if source=="prints" else "depth_model")
    pred=[];folds=[]
    for w,test in f[f.split.ne("cal")].groupby("week"):
        start=w.start_time.tz_localize("UTC").value
        train=f[(f.week<w)&(f.endX<start)&f.status.ge(0)]
        assert len(train)>100 and train.signal.max()<test.signal.min()
        for name,features in [("clock",["minutes","score"]),(extended,["minutes","score",*extras])]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000))
            model.fit(train[features],train.status.eq(1))
            cut=np.quantile(model.predict_proba(train[features])[:,1],.75)
            p=model.predict_proba(test[features])[:,1]
            pred.append(test.assign(model=name,p=p,allow=p<=cut,cut=cut))
            folds.append(dict(week=str(w),model=name,train=len(train),train_last_exit=int(train.endX.max()),
                              first_test=int(test.signal.min()),cut=float(cut)))
    f=pd.concat(pred,ignore_index=True)
    f.to_parquet(OUT/(prefix+"_predictions.parquet"),index=False)
    pd.DataFrame(folds).to_csv(OUT/(prefix+"_folds.csv"),index=False)
    metrics=[]
    for (name,split),g in pd.concat([f,f.assign(split="all")]).groupby(["model","split"]):
        for cond,h in [("known",g[g.status.ge(0)]),("started",g[g.status.gt(0)])]:
            y=h.status.eq(1)
            metrics.append(dict(model=name,split=split,scope=cond,n=len(h),single=int(y.sum()),
                auc=roc_auc_score(y,h.p),brier=brier_score_loss(y,h.p),flagged=int((~h.allow).sum()),
                high_rate=y[~h.allow].mean(),others_rate=y[h.allow].mean()))
    pd.DataFrame(metrics).to_csv(OUT/(prefix+"_quality.csv"),index=False)
    base=f[f.model.eq("clock")]
    dates=sorted(base.day.unique())
    original,base_days=select_account(base,dates,"X")
    ledgers={"all":base_days}
    for name,g in f.groupby("model"):
        _,days=select_account(g[g.allow],dates,"X")
        ledgers[name]=days
    cash=pd.concat([d.cash.rename(k) for k,d in ledgers.items()],axis=1)
    results=[];null=[];rng=np.random.default_rng(420643)
    random_scores=[]
    for name,g in f.groupby("model"):
        raw=g.merge(original[["id"]],on="id",validate="one_to_one")
        indices={day:v.index.to_numpy() for day,v in raw.groupby("day")}
        keep={day:int(raw.loc[ii,"allow"].sum()) for day,ii in indices.items()}
        for seed in range(100):
            ids=np.concatenate([rng.choice(ii,keep[day],replace=False) for day,ii in indices.items()])
            v=raw.loc[ids,["id","signal","pnlX","endX","day"]]
            _,d=select_account(v,dates,"X")
            assert int(d.orders.sum())==len(ids)
            np.testing.assert_array_equal(d.orders.to_numpy(),[keep.get(day,0) for day in d.index])
            random_scores.append(d.cash.rename(f"{name}_{seed}"))
        _,d=select_account(raw[raw.allow],dates,"X")
        ledgers["locked_"+name]=d
    matched=pd.concat([cash,*random_scores,ledgers["locked_clock"].cash,ledgers["locked_"+extended].cash],axis=1)
    known=matched.notna().all(axis=1)
    for split,calendar in [("all",dates),*[(s,sorted(h.day.unique())) for s,h in base.groupby("split")]]:
        for name,d in ledgers.items():
            view=d.loc[calendar].copy()
            view["cash"]=view.cash.where(known.loc[calendar])
            results.append(dict(split=split,policy=name,**numbers(view)))
        for name in ["clock",extended]:
            locked=next(r for r in results if r["split"]==split and r["policy"]=="locked_"+name)
            controls=[]
            for j in range(100):
                daily=pd.DataFrame(dict(cash=matched.loc[calendar,f"{name}_{j}"].where(known.loc[calendar]),orders=0))
                controls.append(numbers(daily))
            nc=pd.DataFrame(controls)
            null.append(dict(split=split,model=name,matches=100,common_days=locked["days"],
                actual_cash=locked["cash"],null_median=nc.cash.median(),cash_as_good=nc.cash.ge(locked["cash"]-1.e-8).sum(),
                actual_week=locked["week_median"],null_week_median=nc.week_median.median(),
                week_as_good=nc.week_median.ge(locked["week_median"]-1e-8).sum()))
    pd.DataFrame(results).to_csv(OUT/(prefix+"_accounts.csv"),index=False)
    pd.DataFrame(null).to_csv(OUT/(prefix+"_null.csv"),index=False)
    (OUT/(prefix+"_verification.json")).write_text(json.dumps(dict(
        **audit,walk_forward_fits=len(folds),signals=len(base),
        first_test=dates[0],last_test=dates[-1],identical_daily_reservation_checks=200*len(dates))),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",choices=["prints","depth"],default="prints")
    run(parser.parse_args().source)
