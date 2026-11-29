"""Snapshot both target-level queues at publication and measure fixed asymmetry out of sample."""
import json
import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from spectrum.market import queue
from experiments.landmark_level_routes.paths import LAT
from .dataset import OUT
from .evaluate import select_account
from .poi_range_prints import numbers


def depths(source,g,prefix_check):
    final=np.flatnonzero((source["flags"]&128)!=0)
    assert len(final) and final[-1]==len(source["ts"])-1
    feed=dict(source);feed["ts"]=np.repeat(source["ts"][final],np.diff(np.r_[-1,final]))
    ts=np.repeat(g.signal.to_numpy(),2)+1
    side=np.tile([1,-1],len(g))
    prices=np.round(g[["lower","upper"]].to_numpy().ravel()*10).astype(np.int64)*LAT
    index=feed["ts"].searchsorted(ts.max(),"left")
    # The next record only prompts insertion before its mutation.
    view={k:v[:index+1] for k,v in feed.items()}
    _,_,_,ahead=queue.probe(view,ts,side,prices,ts)
    assert (ahead>=0).all()
    if prefix_check:
        # Remove ALL unpublished records and use an inert timestamp to read ahead.
        i=feed["ts"].searchsorted(ts[0],"left")
        tail={k:np.r_[v[:i],v[i-1]] for k,v in feed.items()}
        tail["ts"][-1]=ts[0];tail["flags"][-1]=0;tail["action"][-1]=0
        _,_,_,before=queue.probe(tail,ts[:2],side[:2],prices[:2],ts[:2])
        np.testing.assert_array_equal(before,ahead[:2])
    return pd.DataFrame(dict(id=g.id,bid_queue=ahead[::2],ask_queue=ahead[1::2]))


def run(scope):
    archive=json.loads((OUT/"poi_range_fifo_all_sources.json").read_text(encoding="utf8"))
    assert hashlib.sha256(Path(queue.__file__).read_bytes()).hexdigest()==archive["queue_sha"]
    dates=pd.Series(archive["days"])
    if scope=="monthly_first_five":
        dates=dates.groupby(dates.str[:7]).head(5)
    prefix="poi_range_depth" if scope=="monthly_first_five" else "poi_range_depth_all"
    geo=pd.read_parquet(OUT/"poi_range_pairs.parquet").query(
        "stage=='touch' and horizon=='landmark' and method=='market'")
    fifo=pd.concat([pd.read_parquet(OUT/"range_fifo_days"/(d+"_pairs.parquet")) for d in dates])
    f=fifo.query("stage=='touch' and horizon=='landmark'").merge(
        geo[["id","lower","upper"]],on="id",validate="one_to_one")
    folder=OUT/"range_depth_days";folder.mkdir(exist_ok=True)
    groups={}
    for r in archive["source_files"]:
        if r["day"] in set(dates) and not (folder/(r["day"]+".parquet")).exists():
            groups.setdefault((r["archive"],r["member"]),[]).append(r)
    for (zipfile,member),rows in groups.items():
        fields=["key","first_ordinal","last_ordinal","route","records"]
        requests=[{k:r[k] for k in fields} for r in rows];lookup={r["key"]:r["day"] for r in rows}
        for key,feed in queue.capture_tapes(zipfile,member,requests,block_records=262144):
            day=lookup[key];g=f[f.day.eq(day)].sort_values(["signal","id"])
            dest=folder/(day+".parquet")
            if g.empty:table=pd.DataFrame(columns=["id","bid_queue","ask_queue"])
            else:table=depths(feed,g,day==dates[dates.str[:7].eq(day[:7])].iat[0])
            tmp=dest.with_suffix(".partial");table.to_parquet(tmp,index=False);tmp.replace(dest)
            print(day,len(table),flush=True)
    frame=f.merge(pd.concat([pd.read_parquet(folder/(d+".parquet")) for d in dates]),
                  on="id",validate="one_to_one")
    denom=frame.bid_queue+frame.ask_queue
    frame["asymmetry"]=(frame.bid_queue-frame.ask_queue).abs()/np.maximum(1,denom)
    frame["allow"]=frame.asymmetry<=frame[frame.day.lt("2026-06-01")].asymmetry.quantile(.75)
    frame.to_parquet(OUT/(prefix+".parquet"),index=False)
    arrivals=pd.concat([pd.read_parquet(OUT/"range_fifo_days"/(d+"_legs.parquet")) for d in dates])
    observed=arrivals.query("stage=='touch' and horizon=='landmark' and ahead>=0").merge(
        frame[["id","bid_queue","ask_queue","signal"]],on="id",validate="many_to_one")
    assert (observed.arrival-observed.signal==LAT).all()
    causal=np.where(observed.side.eq(1),observed.bid_queue,observed.ask_queue)
    diff=observed.ahead.to_numpy()-causal
    arrival_check=dict(legs=len(diff),changed_in_next_100ms=int(np.count_nonzero(diff)),
        largest_absolute_change=int(np.abs(diff).max()),median_absolute_change=float(np.median(np.abs(diff))))
    res=[];null=[]
    rng=np.random.default_rng(42831)
    for split,ts in [("test_plus_forward",dates[dates.ge("2026-06-01")]),
            ("summer",dates[(dates.ge("2026-06-01"))&(dates.le("2026-09-01"))]),
            ("late",dates[dates.gt("2026-09-01")])]:
        g=frame[frame.day.isin(ts)]
        original,base=select_account(g,ts,"X")
        _,filtered=select_account(g[g.allow],ts,"X")
        locked=g.merge(original[["id"]],on="id",validate="one_to_one")
        _,strict=select_account(locked[locked.allow],ts,"X")
        controls=[]
        for j in range(100):
            idx=np.concatenate([rng.choice(z.index,int(z.allow.sum()),replace=False) for _,z in locked.groupby("day")])
            _,d=select_account(locked.loc[idx],ts,"X")
            assert d.orders.equals(strict.orders)
            controls.append(d.cash.rename(j))
        known=pd.concat([base.cash,strict.cash,filtered.cash,*controls],axis=1).notna().all(axis=1)
        for scope,mask in [("known",g.status.ge(0)),("started",g.status.gt(0))]:
            h=g[mask];y=h.status.eq(1);p=h.asymmetry
            res.append(dict(split=split,scope=scope,dates=len(ts),n=len(h),single=y.sum(),
                bid_zero=h.bid_queue.eq(0).sum(),ask_zero=h.ask_queue.eq(0).sum(),empty_both=(h.bid_queue+h.ask_queue).eq(0).sum(),
                median_bid=h.bid_queue.median(),median_ask=h.ask_queue.median(),
                auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan,high_n=(~h.allow).sum(),
                high_rate=y[~h.allow].mean(),others_rate=y[h.allow].mean()))
        nc=pd.concat(controls,axis=1).loc[known].sum()
        st=strict.cash.loc[known].sum()
        null.append(dict(split=split,known=int(known.sum()),full_calendar=len(ts),
             mechanical=base.cash.loc[known].sum(),actual=filtered.cash.loc[known].sum(),
             strict=st,strict_orders=strict.orders.sum(),as_good=nc.ge(st-1e-8).sum(),null_median=nc.median(),
             base_week=numbers(base.assign(cash=base.cash.where(known)))["week_median"],
             actual_week=numbers(filtered.assign(cash=filtered.cash.where(known)))["week_median"],
             observed_weeks=numbers(filtered.assign(cash=filtered.cash.where(known)))["weeks"]))
    pd.DataFrame(res).to_csv(OUT/(prefix+"_quality.csv"),index=False)
    pd.DataFrame(null).to_csv(OUT/(prefix+"_accounts.csv"),index=False)
    (OUT/(prefix+"_verification.json")).write_text(json.dumps(dict(dates=dates.tolist(),rows=len(frame),
        months=dates.str[:7].nunique(),prior_observations=len(frame[frame.day.lt("2026-06-01")]),
        threshold=float(frame[frame.day.lt("2026-06-01")].asymmetry.quantile(.75)),
        arrival_comparison=arrival_check,source_sha=archive["queue_sha"])),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=["monthly_first_five","all"],default="monthly_first_five")
    run(parser.parse_args().scope)
