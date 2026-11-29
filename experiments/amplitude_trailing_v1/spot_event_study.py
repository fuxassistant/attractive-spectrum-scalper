"""Gold range opportunity at named clocks and archived BLS release windows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from . import spot_bars as sb
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

HERE=Path(__file__).parent
CLOCKS=[("tokyo_0900","Asia/Tokyo",540),("shanghai_0900","Asia/Shanghai",540),
        ("shanghai_1015","Asia/Shanghai",615),("shanghai_1415","Asia/Shanghai",855),
        ("shanghai_2000","Asia/Shanghai",1200),("london_0800","Europe/London",480),
        ("london_1030","Europe/London",630),("london_1500","Europe/London",900),
        ("london_1600","Europe/London",960),("ny_0820","America/New_York",500),
        ("ny_0830","America/New_York",510),("ny_0930","America/New_York",570),
        ("ny_1000","America/New_York",600),("ny_1329","America/New_York",809),
        ("ny_1400","America/New_York",840)]
METRICS=["pre_range_bps","post_range_bps","net_move_bps","price_efficiency","center_recross",
         "cross_both_sides","zone_admitted","attempt_known","fill","cash","standing_lo","standing_hi","ambiguity"]


@njit(cache=True)
def evaluate(bars,ix,fee):
    out=np.full((len(ix),13),np.nan)
    for i,t in enumerate(ix):
        if t<24 or t+12>len(bars):continue
        x=bars[t-24:t];f=bars[t:t+12]
        if not np.isfinite(x[:,0]).all() or not np.isfinite(f[:9,0]).all():continue
        ref=x[-1,3]
        pre=(x[-9:,1].max()-x[-9:,2].min())*10000/ref
        r=f[:9];rng=(r[:,1].max()-r[:,2].min())*10000/ref
        close=r[:,3];move=(close[-1]-ref)*10000/ref
        travel=abs(close[0]-ref)
        for j in range(1,9):travel+=abs(close[j]-close[j-1])
        out[i,0:4]=np.array([pre,rng,move,abs(close[-1]-ref)/max(.01,travel)])
        # Reversal is counted only on complete close marks; opposite high/low in one bar is not an ordered rotation.
        width=max(.20,(x[-9:,1].max()-x[-9:,2].min()))
        arms=0;last=0;transitions=0
        for cl in close:
            sign=1 if cl>=ref+.20*width else -1 if cl<=ref-.20*width else 0
            if sign:
                if last and last!=sign:transitions+=1
                arms|=1 if sign==1 else 2
                last=sign
        out[i,4]=transitions;out[i,5]=int(arms==3)
        low,high,z=sb.zone(x,False)
        if not np.isfinite(z[0]):
            out[i,6:13]=np.array([0.,1.,0.,0.,0.,0.,0.])
            continue
        y=sb.outcomes(f,ref,low,high,sb.MENU[1:2],fee)[0,0]
        out[i,6]=1.
        known=y[0]!=2;paid=np.isfinite(y[4])
        out[i,7]=int(known);out[i,8]=int(paid)
        out[i,9]=y[1]-fee*int(paid) if known else np.nan
        out[i,10]=y[8]-fee*int(paid);out[i,11]=y[9]-fee*int(paid)
        if np.isfinite(y[8]):out[i,12]=int(y[9]>y[8]+1e-9)
    return out


def rows(yr,df):
    ts=df.timestamp_ms.to_numpy()//60000
    first=ts[0]//1440*1440;last=ts[-1]//1440*1440
    b=np.full((last-first+1440,5),np.nan)
    b[ts-first]=df[["open","high","low","close","tick_volume"]].to_numpy()
    dates=pd.date_range(f"{yr}-01-01",f"{yr}-12-31",freq="B")
    result=[]
    for name,tz,wall in CLOCKS:
        evt=(dates+pd.to_timedelta(wall,unit="m")).tz_localize(tz).tz_convert("UTC")
        minutes=evt.to_numpy(dtype="datetime64[m]").astype("int64")
        for shift in (-60,-30,0,30,60):
            x=evaluate(b,minutes+shift-first,.50)
            result.append(pd.DataFrame(x,columns=METRICS).assign(clock=name,shift=shift,
                         date=dates.strftime("%Y-%m-%d"),local_weekday=dates.weekday,utc_minute=minutes%1440))
    return pd.concat(result,ignore_index=True)


def bootstrap(diff):
    d=diff.dropna().to_numpy(dtype=float)
    if not len(d):return np.nan,np.nan,np.nan,np.nan,0
    rng=np.random.default_rng(4406)
    means=np.concatenate([d[rng.integers(0,len(d),(100,len(d)))].mean(1) for _ in range(40)])
    ci=np.quantile(means,[.025,.975])
    return d.mean(),np.median(d),ci[0],ci[1],len(d)


def matched_bls(frame,dates):
    s=frame[frame.clock.eq("ny_0830")]
    base=s[s["shift"].eq(0)].copy().set_index("date",drop=False)
    base["day"]=pd.to_datetime(base.date)
    all_events=set(dates.date)
    matches=[]
    for ev in dates.itertuples(index=False):
        if ev.date not in base.index:continue
        v=base.loc[ev.date]
        if not np.isfinite(v.pre_range_bps):continue
        distance=(base.day-v.day).dt.days
        proposals=base[base.local_weekday.eq(v.local_weekday)&base.day.dt.year.eq(v.day.year)&~base.index.isin(all_events)&
                       distance.abs().le(42)&base.pre_range_bps.notna()].copy()
        proposals["distance"]=distance.loc[proposals.index]
        proposals["loss"]=abs(np.log((proposals.pre_range_bps+.10)/(v.pre_range_bps+.10)))+.02*proposals.distance.abs()/7
        selected=[]
        for mask in [proposals.distance.lt(0),proposals.distance.gt(0)]:
            sub=proposals[mask].sort_values(["loss","distance"])
            if not len(sub):continue
            selected.append(sub.iloc[0])
        if len(selected)!=2:continue
        donor=pd.DataFrame(selected)
        rec=dict(date=ev.date,release=ev.kind,pre_control=donor.iloc[0].date,post_control=donor.iloc[1].date)
        for metric in METRICS:
            values=donor[metric]
            rec[metric]=v[metric];rec["control_"+metric]=values.mean() if values.notna().all() else np.nan
        matches.append(rec)
    return pd.DataFrame(matches)


def run(out,start,end,cal):
    if out.exists() and any(p.name!="protocol.json" for p in out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(start=start,end=end,source=sha256(Path(__file__)),bars=sha256(sb.SOURCE),calendar=sha256(cal),
        fixed_design="Past 24 completed minutes, future 9; broker costs unavailable, assumed USD/oz 0.50; synthetic standing-barrier interval",
        comparators="Per same-date named clock compare -30/+30 and -60/+60; CPI and jobs compare actual 08:30 local vs two other same-weekday dates within 42 days selected by pre-9m price range, one each side, same year",
        limits="Historical final BLS calendar, not point-in-time vintages; design supports event description only. Local clock labels do not establish that an auction occurred. Intervals for release pairs are descriptive day-resampling and can reuse a donor. Descriptive tests are multiple.")
    write_json(out/"protocol.json",cfg)
    f=pd.concat([rows(yr,df) for yr,df in sb.years(sb.SOURCE,start,end)],ignore_index=True)
    f.to_parquet(out/"clock_observations.parquet",index=False,compression="zstd")
    caldf=pd.read_csv(cal)
    caldf=caldf[caldf.time_eastern.isin(["08:30 AM","8:30 AM"])]
    m=matched_bls(f,caldf)
    m.to_csv(out/"release_matches.csv",index=False)
    res=[]
    for rel,g in m.groupby("release"):
        for metric in METRICS:
            effect,med,low,high,n=bootstrap(g[metric]-g["control_"+metric])
            paired=g[[metric,"control_"+metric]].dropna()
            res.append(dict(release=rel,metric=metric,n=n,event_mean=paired[metric].mean(),
                control_mean=paired["control_"+metric].mean(),delta=effect,median_delta=med,ci_low=low,ci_high=high))
    pd.DataFrame(res).to_csv(out/"release_effects.csv",index=False)
    timeline=[]
    for name,group in f.groupby("clock"):
        for metric in ["post_range_bps","center_recross","cross_both_sides","cash"]:
            wide=group.pivot(index="date",columns="shift",values=metric)
            for distance in [30,60]:
                diff=wide[0]-(wide[-distance]+wide[distance])*.5
                effect,med,low,high,n=bootstrap(diff)
                timeline.append(dict(clock=name,metric=metric,control_minutes=distance,n=n,
                                     delta=effect,median_delta=med,ci_low=low,ci_high=high))
    pd.DataFrame(timeline).to_csv(out/"clock_placebos.csv",index=False)
    write_json(out/"receipt.json",dict(protocol=sha256(out/"protocol.json"),rows=len(f),matched_releases=len(m),
        dates=int(f.date.nunique()),release_sha=sha256(out/"release_effects.csv"),clock_sha=sha256(out/"clock_placebos.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("calendar",type=Path)
    p.add_argument("--start",type=int,default=2012);p.add_argument("--end",type=int,default=2023)
    a=p.parse_args();run(a.out,a.start,a.end,a.calendar)
