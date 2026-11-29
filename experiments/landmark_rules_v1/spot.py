"""Long-history XAUUSD check: choose an entry/exit rule by a price and clock landmark.

Rules and time cutoffs are fixed in source. Tests use a single nonoverlapping account.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import ExtraTreesRegressor
from experiments.range_game_v1 import state
from experiments.range_game_v1.run import cohorts
from experiments.amplitude_player_v1.account import date_interval

OUT=Path("research_results/landmark_rules_v1/spot")
NAMES=["touch_center","inward_center","inward_far","touch_far","lock_to_center"]
COLS=["width48","alternations48","position48","center_cross48","outside12","path_eff12",
      "center_drift8","width_change8","width_ratio12","width_ratio96","today_location","prev_location",
      "vwap_gap3","vwap_gap15","vwap_gap60","vwap_slope15","dispersion15","cross_vwap15_count12","ticks_ratio"]


@njit(cache=True)
def play(o,c,lo,hi,arm):
    # 12-minute slot: wait <=3 minutes for entry, position <=9 minutes.
    w=hi-lo
    tagged=0
    for j in range(4):
        if not np.isfinite(c[j]):
            return np.nan,0
        z=(c[j]-lo)/w
        if z < -.10 or z > 1.10:
            break
        side=1 if z<=.18 else (-1 if z>=.82 else 0)
        if arm in (1,2):
            if tagged and ((tagged==1 and .18<z<=.45) or (tagged==-1 and .55<=z<.82)):
                side=tagged
            else:
                if side:
                    tagged=side
                continue
        if not side:
            continue
        if not np.isfinite(o[j]):
            return np.nan,0
        paid=o[j]
        stop=lo-.10*w if side==1 else hi+.10*w
        if side*(c[j]-stop)<=0:
            continue
        target=(lo+hi)/2
        if arm==2 or arm==3:
            target=hi if side==1 else lo
        for k in range(j+1,j+10):
            if not np.isfinite(o[k]):
                return np.nan,1
            if k==j+9:
                return side*(o[k]-paid)-.5,1
            if not np.isfinite(c[k]):
                return np.nan,1
            if side*(c[k]-target)>=0 or side*(c[k]-stop)<=0:
                return side*(o[k]-paid)-.5,1
            if arm==4 and side*(c[k]-paid)>.5+.25*w:
                new=paid+side*(.5+.5*(side*(c[k]-paid)-.5))
                if side*(o[k]-new)>.01 and side*(new-stop)>0:
                    stop=new
    return 0.,0


def clock(minutes):
    utc=pd.DatetimeIndex(pd.to_datetime(minutes,unit="m",utc=True))
    london=utc.tz_convert("Europe/London")
    ny=utc.tz_convert("America/New_York")
    lm=london.hour*60+london.minute
    nm=ny.hour*60+ny.minute
    # Regular local-time landmarks. No holiday/event assertion.
    return np.select([nm>=13*60+29,nm>=9*60+30,nm>=8*60+20,lm>=10*60+30,lm>=8*60],
                     ["after_settle","us_cash_to_settle","comex_to_cash","lbma_am_to_comex","london_to_lbma_am"],
                     default="before_london")


def build():
    parts=[]
    ix=[state.FEATURES.index(c) for c in COLS]
    for year in range(2018,2027):
        rows=[]
        for s in state.load_year(year):
            for j in range(0,109,12):
                if not s["valid"][j] or not s["x"][j,state.FEATURES.index("vwap_ready60")]:
                    continue
                lo=s["lower"][j]
                hi=s["upper"][j]
                z=(s["signal_close"][j]-lo)/(hi-lo)
                if not 0<=z<=1:
                    continue
                cash=[];fills=[]
                for arm in range(len(NAMES)):
                    price,n=play(s["opens"][j:j+13],s["signal_close"][j:j+13],lo,hi,arm)
                    cash.append(price);fills.append(n)
                rows.append([s["episode_id"]+j,*s["x"][j,ix],*cash,*fills])
        frame=pd.DataFrame(rows,columns=["minute",*COLS,*NAMES,*["n_"+k for k in NAMES]])
        frame["year"]=year
        parts.append(frame)
    d=pd.concat(parts,ignore_index=True)
    d["interval"]=clock(d.minute)
    # Three economically interpretable regions relative to two VWAP levels.
    d["location"]=np.where((d.vwap_gap15*d.vwap_gap60)<=0,"between_vwap15_60",
                   np.where(d.vwap_gap15<0,"below_both","above_both"))
    d.to_parquet(OUT/"anchor_menu.parquet",index=False)
    return d


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    d=build()
    train=(d.year<=2021)&d[NAMES].notna().all(axis=1)
    cal=d.year.isin([2022,2023])
    test=d.year>=2024
    y=d[NAMES].to_numpy()
    fills=d[["n_"+n for n in NAMES]].to_numpy()
    tables={}
    prior=y[train].mean(axis=0)
    for keys in [("location",),("interval",),("location","interval")]:
        cols=list(keys)
        grouped=d[train].groupby(cols)[NAMES]
        means=grouped.sum().add(200*prior,axis=1).div(grouped.size()+200,axis=0)
        ix=pd.MultiIndex.from_frame(d[cols]) if len(cols)>1 else d[cols[0]]
        tables["by_"+"_".join(cols)]=means.reindex(ix).fillna(dict(zip(NAMES,prior))).to_numpy()
    tables["fixed"]=np.broadcast_to(prior,y.shape)
    x=pd.concat([d[COLS],pd.get_dummies(d[["interval","location"]],dtype=int)],axis=1)
    model=ExtraTreesRegressor(n_estimators=16,max_depth=7,min_samples_leaf=120,n_jobs=3,random_state=349)
    model.fit(x[train],y[train])
    tables["tree"]=model.predict(x)
    joblib.dump(dict(model=model,columns=x.columns.tolist()),OUT/"model.joblib")
    rows=[]
    calendars=cohorts(pd.to_datetime(d.minute,unit="m").dt.strftime("%Y-%m-%d"))
    date=pd.to_datetime(d.minute,unit="m").dt.strftime("%Y-%m-%d")
    fixed=tables["fixed"].argmax(axis=1)
    fnet=y[np.arange(len(d)),fixed]
    for name,scores in tables.items():
        choice=scores.argmax(axis=1)
        top=scores.max(axis=1)
        for mode in ("forced","positive","top_decile"):
            cutoff={"forced":-np.inf,"positive":0.,"top_decile":np.quantile(top[cal],.90)}[mode]
            active=top>=cutoff
            actual=np.where(active,y[np.arange(len(d)),choice],0.)
            n=np.where(active,fills[np.arange(len(d)),choice],0)
            for cohort,days in calendars.items():
                mask=date.isin(days)&test
                common=mask&np.isfinite(actual)&np.isfinite(fnet)
                delta=(actual[common]-np.where(active[common],fnet[common],0.))
                daily=pd.Series(delta,index=date[common]).groupby(level=0).sum()
                lo,hi=date_interval(daily) if len(daily) else (np.nan,np.nan)
                rows.append(dict(policy=name,mode=mode,cohort=cohort,anchors=int(mask.sum()),armed=int(active[mask].sum()),
                    known_net=np.nansum(actual[mask]),fills=n[mask].sum(),unknown=(~np.isfinite(actual[mask])).sum(),
                    matched_rule_delta=delta.sum(),week_lo=lo,week_hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    d[train].groupby(["interval","location"])[NAMES].mean().to_csv(OUT/"conditional_rule_values.csv")
    print("train",train.sum(),"calendar",d.groupby("year").size().to_dict())

if __name__=="__main__":
    run()


