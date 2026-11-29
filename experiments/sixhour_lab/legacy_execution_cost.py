"""At the GRU clocks, forecast the worst one-side 100ms crossing cost using only prior receipts."""
import argparse
from datetime import datetime
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run


FORECAST=DEST/"switch_cost_forecasts.parquet"
RISK=["tempo","last8","range15","dwell_dist","volume_dist","updates5","book_now","book_change","log_depth"]
RISK += [f"w{w}_{x}" for w in (15,60,300) for x in ("contracts","range","efficiency","flips","spread_churn")]


def panel():
    raw=pd.read_parquet(DEST/"schedule.parquet").sort_values("available_ms")
    base=RESULT.parents[1]/"sixhour_flow"
    paths={p.stem:p for p in (base/"events").glob("*.parquet")}
    july=base/"july03/events.parquet"
    if july.exists() and "2026-07-03" not in paths:
        paths["2026-07-03"]=july
    fields=pd.concat([pd.read_parquet(p,columns=["decision_ns","date",*RISK]) for p in paths.values()])
    fields=fields.rename(columns={"date":"day","decision_ns":"feature_ns"}).sort_values("feature_ns")
    assert not fields.feature_ns.duplicated().any()
    raw["clock_ns"]=raw.available_ms*1_000_000
    d=pd.merge_asof(raw,fields,left_on="clock_ns",right_on="feature_ns",by="day",
                    tolerance=300_000_000_000,direction="backward",allow_exact_matches=False)
    d["age_s"]=(d.clock_ns-d.feature_ns)/1e9
    assert d.age_s.dropna().between(0,300,inclusive="right").all()
    d["halfspread"]=(d.dec_ask-d.dec_bid)/2
    d["bid_depth"]=np.log1p(d.dec_bsize)
    d["ask_depth"]=np.log1p(d.dec_asize)
    minutes=d.available_ms.mod(86400000)/60000
    d["clock_sin"]=np.sin(minutes*(2*np.pi/1440))
    d["clock_cos"]=np.cos(minutes*(2*np.pi/1440))
    mid=(d.dec_ask+d.dec_bid)/2
    known=d.dec_seg.ge(0)&d.fill_seg.eq(d.dec_seg)
    d["target"]=np.maximum(d.fill_ask-mid,mid-d.fill_bid).where(known)
    d["week"]=pd.to_datetime(d.day).dt.to_period("W-SUN").dt.start_time
    return d


def make():
    d=panel()
    d["mature_ms"]=d.available_ms+100
    base=["halfspread","clock_sin","clock_cos","bid_depth","ask_depth"]
    models={"q80_phase":None,"q80_quote":base,"q80_quote_renko_flow":[*base,"age_s",*RISK]}
    for col in models:
        d[col]=d.halfspread
    d["latest_training_ms"]=-1
    for start,g in d.groupby("week"):
        t=start.value//1000000
        train=d[(d.mature_ms<t)&(d.mature_ms>=t-56*86400000)&d.target.notna()]
        if train.day.nunique()<10:
            continue
        assert train.mature_ms.max()<g.available_ms.min()
        d.loc[g.index,"latest_training_ms"]=train.mature_ms.max()
        # The by-hour control has the same 56-day history as both regressions.
        hour=(train.available_ms//3600000)%24
        fallback=train.target.quantile(.8)
        group=train.groupby(hour).target.quantile(.8)
        d.loc[g.index,"q80_phase"]=((g.available_ms//3600000)%24).map(group).fillna(fallback)
        for name,features in models.items():
            if features is None:
                continue
            model=HistGradientBoostingRegressor(loss="quantile",quantile=.8,max_iter=40,max_leaf_nodes=7,
                              min_samples_leaf=100,l2_regularization=5.,early_stopping=False,random_state=311)
            with threadpool_limits(limits=1):
                model.fit(train[features],train.target)
                pred=model.predict(g[features])
            d.loc[g.index,name]=np.maximum(0.,pred)
    assert (d.latest_training_ms<d.available_ms).all()
    cols=["available_ms",*models]
    published=d[cols].copy()
    reference=d.set_index("available_ms").q80_quote_renko_flow
    prior=reference.reindex(d.available_ms.to_numpy()-7*86400000).to_numpy()
    missing=~np.isfinite(prior)
    prior[missing]=d.halfspread.to_numpy()[missing]
    published["q80_prior_week"]=prior
    published.to_parquet(FORECAST,index=False)
    d["q80_prior_week"]=prior
    d.to_parquet(DEST/"switch_cost_audit.parquet",index=False)
    rows=[]
    for split,start,stop in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),
                             ("september_common","2026-09-02","2026-09-10")):
        group=d[d.day.between(start,stop)&d.target.notna()]
        for model in ("halfspread",*models,"q80_prior_week","fixed_0225"):
            forecast=np.full(len(group),.225) if model=="fixed_0225" else group[model].to_numpy()
            good=np.isfinite(forecast)
            y=group.target.to_numpy()[good]
            p=forecast[good]
            rows.append(dict(split=split,method=model,known=len(y),days=group.loc[good,"day"].nunique(),
                actual_q80=np.quantile(y,.8),forecast_median=np.median(p),coverage=(y<=p+1e-7).mean(),
                pinball=mean_pinball_loss(y,p,alpha=.8),mean_cost=y.mean(),max_cost=y.max()))
    pd.DataFrame(rows).to_csv(DEST/"switch_cost_accuracy.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--keys",nargs="+",default=["seed31_oneway0.225","correctday_seed31_oneway0.225"])
    a=p.parse_args()
    if not FORECAST.exists():
        make()
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    assert depth.is_file()
    due=datetime.fromisoformat(a.until)
    for key in a.keys:
        for mode in ("daily_clock","spell_clock"):
            run(31,.225,due,depth_path=depth,tag="cost_forecast_"+mode,
                source_key=key,account_mode=mode,published_costs=FORECAST)
