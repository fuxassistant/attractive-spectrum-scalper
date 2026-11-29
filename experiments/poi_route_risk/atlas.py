"""Portable multi-day route viewer; any prepared capture can be included."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .learn import KEY
from .prepare import CACHE,NS,OUT,SCALES,clock


def pack(day,routes,opening):
    s = pd.read_parquet(CACHE/day/"seconds.parquet").iloc[::5].copy()
    bricks = pd.read_parquet(CACHE/day/"bricks.parquet")
    seconds = (s.t.to_numpy()-clock(day,"00:00","UTC"))//NS
    data = pd.DataFrame(dict(mid=(s.bid+s.ask)/2)).reset_index(drop=True)
    for k in ("vw60","vw300","vw1800","vwlon"):
        data[k] = s[k].to_numpy()
    for sc in SCALES:
        b = bricks[bricks.sc==sc]
        if b.empty:
            data[f"re{sc}"] = np.nan
            continue
        j = b.t.to_numpy().searchsorted(s.t.to_numpy(),side="right")-1
        idx = np.maximum(j,0)
        live = (j>=0)&(b.seg.to_numpy()[idx]==s.seg.to_numpy())
        data[f"re{sc}"] = np.where(live,b.px.to_numpy()[idx],np.nan)
    # Break sampled lines at invalid support instead of drawing across gaps.
    data.loc[(s.seg.to_numpy()<0)|np.r_[False,np.diff(s.seg.to_numpy())!=0],:] = np.nan
    routes = routes.copy()
    routes["sec"] = (routes.decision_ns-clock(day,"00:00","UTC"))//NS
    keep = ["sec","side","zone","target_zone","take","stop","wide_stop","bid","ask","g_risk","g_reward",
            "pre_mae80","mfe50","win80","budget","base_cash","wide_cash","base_kind","wide_kind","touch",
            "pre_mae","mae","mfe","volume300","aggressor300","progress300"]
    keep.extend(c for c in routes if c.startswith(("src_","dst_")))
    encoded = {k:json.loads(data[k].to_json(orient="values",double_precision=2)) for k in data}
    opening = opening.copy()
    for k in ("decision_ns","mature_ns"):
        opening[k] = np.where(opening[k]>0,(opening[k]-clock(day,"00:00","UTC"))/NS,np.nan)
    opening["bell"] = [(clock(day,"08:00","Europe/London") if v=="London"
                        else clock(day,"09:30","America/New_York"))//NS-clock(day,"00:00","UTC")//NS for v in opening.venue]
    show = ["venue","bell","side","outcome","decision_ns","mature_ns","prior_date","prior_side","prior_outcome"]
    return dict(series=encoded,opening=json.loads(opening[show].to_json(orient="records")),
                step=5,start=int(seconds[0]),london=(clock(day,"08:00","Europe/London")
                -clock(day,"00:00","UTC"))//NS,rows=json.loads(routes[keep].to_json(orient="records",double_precision=3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates",nargs="+",default=["2026-06-15","2026-06-16","2026-06-17","2026-06-18"])
    parser.add_argument("--out",type=Path,default=OUT/"atlas.html")
    args = parser.parse_args()
    x = pd.read_parquet(OUT/"routes.parquet")
    paths = pd.read_parquet(OUT/"paths.parquet").query("h==60")
    forecasts = pd.read_parquet(OUT/"risk_predictions.parquet")[KEY+["pre_mae80","mfe50"]]
    pressure = pd.read_parquet(OUT/"zone_pressure.parquet")
    rows = x.merge(paths,on=KEY).merge(forecasts,on=KEY,how="left").merge(pressure,on=KEY)
    rows = rows[rows.date.isin(args.dates)].copy()
    if rows.empty:
        raise ValueError("No matching routes")
    model = joblib.load(OUT/"winner_risk.joblib")
    rows["win80"] = np.maximum(0,model["model"].predict(rows[model["columns"]])+model["shift"])
    # The calibrated forecast is available only after the final calibration date.
    rows.loc[rows.date<"2026-06-01",["win80","pre_mae80","mfe50"]] = np.nan
    cap = rows.g_reward/2
    rows["budget"] = np.where(cap>=rows.g_risk,np.minimum(cap,np.maximum(rows.win80,rows.g_risk)),np.nan)
    openings = pd.read_parquet(OUT/"opening_pairs.parquet")
    days = {}
    for day in args.dates:
        subset = rows[rows.date==day]
        if subset.empty:
            raise ValueError(f"No prepared routes on {day}")
        days[day] = pack(day,subset,openings[openings.date==day])
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    args.out.write_text(html.replace("/*EMBEDDED_DAYS*/{}",json.dumps(days,separators=(",",":"),allow_nan=False)),
                        encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
