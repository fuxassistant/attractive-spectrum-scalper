"""Act after the first FIFO leg is reported, pricing the cancel race and subsequent liquidation."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, LAT

ROOT = Path(__file__).resolve().parents[2]/"research_results"
OUT = ROOT/"sixhour_lab/fifo_first_fill"
FEATURES = ["side","score","minutes","approach_seconds","spread","inventory_mark","drift3","drift30","range30"]


def observe(data, r, wait_ns=0):
    raw,t,b,a,seg=data
    decision=int(r.entry)+LAT+wait_ns
    record=dict(decision=decision,active=False,close_cash=r.pnlX,close_end=r.endX,reason="already_settled")
    if r.entry<0 or not r.side or r.status<0 or decision>=r.expiry or (r.status==2 and r.exit<=decision):
        return record
    j=index_at(raw,t,seg,decision)
    i=index_at(raw,t,seg,int(r.entry))
    record.update(active=True,close_cash=np.nan,close_end=-1,reason="unknown_quote",
        minutes=(r.expiry-decision)/60e9,approach_seconds=(r.entry-r.signal)/1e9)
    if min(i,j)<0 or seg[j]!=seg[i]:
        return record
    quote=(b[j] if r.side==1 else a[j])/10.
    record.update(spread=(a[j]-b[j])/10.,inventory_mark=r.side*(quote-r.opening))
    for seconds in [3,30]:
        k=index_at(raw,t,seg,decision-seconds*10**9)
        if k<0 or seg[k]!=seg[j]:
            continue
        mid=(b[k:j+1]+a[k:j+1])/20.
        record["drift"+str(seconds)]=r.side*(mid[-1]-mid[0])
        if seconds==30:
            record["range30"]=np.ptp(mid)
    cancel=decision+LAT
    if r.status==2 and r.exit<cancel:
        return dict(record,close_cash=r.pnlX,close_end=r.endX,reason="crossed_cancel")
    if r.status==2 and r.exit==cancel:
        return dict(record,reason="simultaneous_cancel")
    if cancel>=r.expiry+LAT:
        return dict(record,close_cash=r.pnlX,close_end=r.endX,reason="scheduled_cancel")
    close=cancel+LAT
    k=index_at(raw,t,seg,close)
    if k<0 or seg[k]!=seg[j]:
        return record
    executable=(b[k] if r.side==1 else a[k])/10.
    return dict(record,close_cash=r.side*(executable-r.opening),close_end=close,reason="cancel_then_market")


def source(path):
    records=pd.read_parquet(path).query("stage=='touch' and horizon=='landmark'").copy()
    if records.empty:
        return records
    data=tape(records.day.iloc[0])
    states=pd.DataFrame([observe(data,r) for r in records.itertuples()],index=records.index)
    return records.join(states)


def forecasts(frame):
    dates=pd.to_datetime(frame.day).dt.to_period("W").dt.start_time
    frame["predicted_increment"]=np.nan
    frame["training_n"]=0
    frame["latest_training_ns"]=-1
    frame["maturity"]=frame[["close_end","endX"]].max(axis=1)
    frame["delta"]=frame.close_cash-frame.pnlX
    for week, idx in frame.groupby(dates).groups.items():
        t=week.value
        train=frame[frame.active&frame.delta.notna()&(frame.maturity<t)&(frame.maturity>=frame.decision)]
        valid=frame.loc[idx]
        eligible=valid[valid.active]
        if len(train)<35 or not len(eligible):
            continue
        model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                            StandardScaler(),Ridge(alpha=40))
        model.fit(train[FEATURES],train.delta)
        frame.loc[eligible.index,"predicted_increment"]=model.predict(eligible[FEATURES])
        frame.loc[eligible.index,"latest_training_ns"]=train.maturity.max()
        frame.loc[eligible.index,"training_n"]=len(train)
    assert (frame.loc[frame.active,"latest_training_ns"]<frame.loc[frame.active,"decision"]).all()
    return frame


def evaluate(f, output=OUT):
    ranges={"spring":("2026-04-01","2026-05-31"),"summer":("2026-06-01","2026-09-01"),
            "september":("2026-09-02","2026-09-25")}
    rows=[]
    dates=json.loads((ROOT/"sixhour_sequence/poi_range_fifo_all_sources.json").read_text())["days"]
    assert set(f.day).issubset(dates) and len(dates)==119
    for day in dates:
        g=f[f.day==day]
        g=g.sort_values(["signal","id"])
        for name in ["hold","flatten_first","negative_3s","weekly_cash"]:
            total=0.
            free=-1
            fills=attempts=changes=0
            for r in g.itertuples():
                if r.signal<free:
                    continue
                choose=(r.active and (name=="flatten_first" or (name=="negative_3s" and r.drift3<0)
                                      or (name=="weekly_cash" and r.predicted_increment>0)))
                pnl,end=(r.close_cash,r.close_end) if choose else (r.pnlX,r.endX)
                attempts+=1
                fills+=r.entry>=0
                changes+=choose
                if not np.isfinite(pnl) or end<0:
                    total=np.nan
                    break
                free=end
                total+=pnl
            rows.append(dict(day=day,policy=name,net=total,attempts=attempts,first_fills=fills,liquidations=changes))
    ledger=pd.DataFrame(rows)
    ledger.to_csv(output/"days.csv",index=False)
    summaries=[]
    for tag,(left,right) in ranges.items():
        all_rows=ledger[ledger.day.between(left,right)]
        calendar=all_rows.pivot(index="day",columns="policy",values="net")
        paired=calendar.notna().all(axis=1)
        calendar.loc[~paired,:]=np.nan
        w=calendar.groupby(pd.to_datetime(calendar.index).to_period("W"))
        weekly=w.sum().where(w.count().eq(w.size(),axis=0)).dropna()
        for name in calendar:
            events=all_rows[(all_rows.policy==name)&all_rows.day.isin(calendar.index[paired])]
            summaries.append(dict(period=tag,policy=name,dates=len(calendar),paired=paired.sum(),
                weeks=len(weekly),net=calendar[name].sum(),median_week=weekly[name].median(),
                median_day=calendar[name].median(),days_two=(events.first_fills>=2).sum(),
                fills=events.first_fills.sum(),close_commands=events.liquidations.sum()))
    pd.DataFrame(summaries).to_csv(output/"scores.csv",index=False)
    reference=pd.read_parquet(ROOT/"sixhour_sequence/poi_range_fifo_all_account_days.parquet")
    reference=reference.query("method=='fifo' and stage=='touch' and horizon=='landmark' and gate=='all'")
    paired=ledger[ledger.policy=="hold"].merge(reference,on="day",validate="one_to_one")
    assert len(paired)==119
    assert np.allclose(paired.net,paired.cash,equal_nan=True) and paired.attempts.eq(paired.orders).all()
    results=[]
    for period,(left,right) in ranges.items():
        g=f[f.day.between(left,right)&f.active&f.predicted_increment.notna()&f.delta.notna()]
        for name,group in [("all",g),("positive",g[g.predicted_increment>0]),("nonpositive",g[g.predicted_increment<=0])]:
            if len(group):
                results.append(dict(period=period,cohort=name,n=len(group),mean_score=group.predicted_increment.mean(),
                   actual_increment=group.delta.mean(),median_delta=group.delta.median(),sum_delta=group.delta.sum(),
                   fraction_positive=(group.delta>0).mean(),rank=group.predicted_increment.corr(group.delta,method="spearman")))
    pd.DataFrame(results).to_csv(output/"paired_actions.csv",index=False)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=sorted((ROOT/"sixhour_sequence/range_fifo_days").glob("*_pairs.parquet"))
    assert len(paths)==119
    with ThreadPoolExecutor(3) as pool:
        f=pd.concat(pool.map(source,paths),ignore_index=True)
    with threadpool_limits(limits=1):
        f=forecasts(f)
    f.to_parquet(OUT/"states.parquet",index=False)
    evaluate(f)


if __name__=="__main__":
    run()
