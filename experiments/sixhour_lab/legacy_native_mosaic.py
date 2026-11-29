"""Price the last four published native maps on actual nonoverlapping shadow positions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .coverage import bounds
from .legacy import RESULT
from .legacy_gc import DEST


SAVE = DEST / "entry_mosaic"
PARENTS = ("seed31_oneway0.225", "delayedfeed_seed31_oneway0.225")
SPLITS = (("all_eval", "2026-04-01", "2026-09-10"), ("spring", "2026-04-01", "2026-05-31"),
          ("summer", "2026-06-01", "2026-09-01"), ("september", "2026-09-02", "2026-09-10"))
TOKEN = ["mid", "unit", "tempo", "side", "spread_now", "w60_prints", "w60_range", "w60_efficiency",
         "w60_signed", "w60_spread_churn", "book_now", "dwell_center", "volume_center", "null_center"]


def token_table():
    base = RESULT.parents[1] / "sixhour_flow"
    files = {p.stem: p for p in (base / "events").glob("*.parquet")}
    if "2026-07-03" not in files and (base / "july03/events.parquet").exists():
        files["2026-07-03"] = base / "july03/events.parquet"
    frames = []
    for day, path in sorted(files.items()):
        z = pd.read_parquet(path, columns=["decision_ns", *TOKEN]).sort_values("decision_ns")
        clock = z.decision_ns.to_numpy()
        assert (np.diff(clock)>0).all()
        pieces = [z[["decision_ns"]].copy()]
        for lag in range(4):
            # Do not join across days. Drop old snapshots after an observation gap.
            s = z.shift(lag)
            fresh = (z.decision_ns - s.decision_ns <= 15*60*10**9)
            s = s.where(fresh)
            unit = s.unit.clip(lower=1)
            part = pd.DataFrame(index=z.index)
            part["age"] = (z.decision_ns - s.decision_ns)/1e9
            part["range"] = s.w60_range/unit
            part["prints"] = s.w60_prints
            part["tempo"] = np.log1p(s.tempo)
            part["spread"] = s.spread_now
            part["churn"] = s.w60_spread_churn
            part["movement"] = (z.mid - s.mid)/unit
            # Raw organizer fields are signed by the most recent brick at their own timestamp.
            for name in ("w60_efficiency", "w60_signed", "book_now"):
                part[name] = s[name]*s.side
            for anchor in ("dwell", "volume", "null"):
                part[anchor] = (s[anchor+"_center"] - z.mid)/unit
            pieces.append(part.add_suffix(f"_{lag}"))
        table = pd.concat(pieces, axis=1)
        table["day"] = day
        frames.append(table)
    return pd.concat(frames,ignore_index=True).sort_values("decision_ns")


def attach(parent, token):
    root = DEST / parent
    f = pd.read_parquet(root / "playbook_cases.parquet").sort_values("signal")
    trace = pd.read_parquet(root / "native_management_trace.parquet",
                            columns=["available_ms", "dec_bid", "dec_ask"])
    f = f.merge(trace,left_on="signal",right_on="available_ms",validate="one_to_one").sort_values("signal")
    f["signal_ns"] = f.signal*10**6
    f = pd.merge_asof(f, token, left_on="signal_ns", right_on="decision_ns", by="day",
                      allow_exact_matches=False, direction="backward", tolerance=300*10**9)
    f["snapshot_age"] = (f.signal_ns-f.decision_ns)/1e9
    assert f.snapshot_age.dropna().between(0,300,inclusive="right").all()
    f["spread_current"] = f.dec_ask-f.dec_bid
    f["dt"] = pd.to_datetime(f.day)
    f["phase_london"] = (f.phase==1).astype(int)
    f["phase_overlap"] = (f.phase==2).astype(int)
    f["clock_hour"] = f.signal.mod(86400000)/3600000.
    for lag in range(4):
        for name in ("movement", "w60_efficiency", "w60_signed", "book_now", "dwell", "volume", "null"):
            f[f"{name}_{lag}"] *= f.direction
    return f


def gate(panel, cols, policy, cadence):
    frame = panel.copy()
    oos = frame.dt >= "2026-04-01"
    frame["pred"] = np.nan
    frame["take"] = False
    frame["cutoff"] = 0
    frame["last_target"] = np.nan
    clock = frame.dt if cadence=="daily" else frame.dt.dt.to_period("W").dt.start_time
    if cadence=="spring_freeze":
        clock = pd.Series(pd.Timestamp("2026-04-01"),index=frame.index)
    for dt, group in frame[oos].groupby(clock[oos]):
        cut = dt.value//1000000
        mature = frame[frame.mature.lt(cut) & frame.signal.lt(cut) & frame.parent.notna()]
        # Reserve the latest 28 days before the cutoff for the admission threshold.
        train = mature[mature.signal.between(cut-168*86400000,cut-28*86400000,inclusive="left")]
        valid = mature[mature.signal>=cut-28*86400000]
        if len(train)<100 or len(valid)<30:
            frame.loc[group.index,"take"] = True
            continue
        model = make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
                              Ridge(alpha=max(25.,.2*len(train))))
        target = train.parent.clip(*train.parent.quantile([.025,.975]).to_list())
        model.fit(train[cols],target)
        floor = np.quantile(model.predict(valid[cols]),.25)
        pred = model.predict(group[cols])
        frame.loc[group.index,["cutoff","last_target"]] = [cut, mature.mature.max()]
        frame.loc[group.index,"pred"] = pred
        frame.loc[group.index,"take"] = pred>=floor
    measured = frame.last_target.notna()
    assert (frame.loc[measured,"last_target"] < frame.loc[measured,"cutoff"]).all()
    cols = ["day","dt","signal","mature","phase","direction","parent","pred","take","cutoff","last_target"]
    return frame.loc[oos,cols].assign(policy=policy,update=cadence)


def features(level):
    cols = ["direction","phase_london","phase_overlap","clock_hour","spread_current"]
    if level=="clock":
        return cols
    cols.append("snapshot_age")
    lags = range(1) if level=="current_map" else range(4)
    for lag in lags:
        geometry = ["null"] if level=="sequence_null" else ["dwell","volume"]
        cols.extend(f"{n}_{lag}" for n in ["range","prints","tempo","spread","churn","w60_efficiency",
                                          "w60_signed","book_now",*geometry])
        if lag:
            cols.extend([f"age_{lag}",f"movement_{lag}"])
    return cols


def summarize(logs, parent, expected, observed):
    records=[]
    controls=[]
    for (name, cadence), log in logs.groupby(["policy","update"]):
        for split, a, b in SPLITS:
            days=expected[(expected>=a)&(expected<=b)]
            tradable=observed.intersection(days)
            g=log[log.dt.between(a,b)].copy()
            cash=g.parent.where(g["take"],0.)
            d=cash.groupby(g.dt).agg(["count","size","sum"])
            daily=d["sum"].where(d["size"]==d["count"]).reindex(tradable,fill_value=0.).reindex(days)
            parent_d=g.groupby("dt").parent.agg(["count","size","sum"])
            base=parent_d["sum"].where(parent_d["size"]==parent_d["count"]).reindex(tradable,fill_value=0.).reindex(days)
            pair=daily.notna()&base.notna()
            known=daily.where(pair)
            week=known.groupby(days.to_period("W")).agg(["count","size","sum"])
            wg=week["sum"].where(week["count"]==week["size"])
            lo,hi=bounds(wg)
            o=g["take"].groupby(g.dt).sum().reindex(tradable,fill_value=0.)
            actual=g[g.dt.isin(days[pair])]
            available=actual[actual.pred.notna()]
            gross=available.parent>0
            records.append(dict(parent=parent,split=split,policy=name,update=cadence,dates=len(days),
                        observed=len(tradable),common_dates=int(pair.sum()),known_net=known.sum(),benchmark=base[pair].sum(),
                        n_active_dates=(o>=2).sum(),green=(known>0).sum(),weekly_median=wg.median(),
                        known_weeks=wg.count(),calendar_lo=lo,calendar_hi=hi,trades=int(o.sum()),
                        input_signals=len(g),paid_fraction=o.sum()/max(1,len(g)),mean_take=actual.loc[actual["take"],"parent"].mean(),
                        mean_skip=actual.loc[~actual["take"],"parent"].mean(),auc_win=(roc_auc_score(gross,available.pred)
                        if gross.nunique()==2 else np.nan),worst_day=known.min(),net_without_best3=known.sum()-known.nlargest(3).sum()))
            # Keep exactly the same weekly and phase turnover in each permutation on all common complete weeks.
            w=wg.dropna().index
            y=actual[actual.dt.dt.to_period("W").isin(w)].copy().reset_index(drop=True)
            if not len(y):
                continue
            decision=y["take"].to_numpy()
            pnl=y.parent.to_numpy()
            groups=y.groupby([y.dt.dt.to_period("W"),"phase"]).indices
            rand=np.random.default_rng(810476)
            perms=np.tile(decision,(599,1))
            for pos in groups.values():
                ix=rand.random((599,len(pos))).argsort(1)
                perms[:,pos]=decision[pos][ix]
            gains=perms*pnl
            wp=y.dt.dt.to_period("W")
            weekly=np.column_stack([gains[:,wp==period].sum(1) for period in w])
            real=wg.loc[w].to_numpy()
            controls.append(dict(parent=parent,split=split,policy=name,update=cadence,weeks=len(w),signals=len(y),
                    actual=real.sum(),null_med=np.median(weekly.sum(1)),week_med=np.median(real),
                    null_week_med=np.median(np.median(weekly,axis=1)),p_total=(1+(weekly.sum(1)>=real.sum()-1e-7).sum())/600,
                    p_week=(1+(np.median(weekly,axis=1)>=np.median(real)-1e-7).sum())/600))
    return pd.DataFrame(records),pd.DataFrame(controls)


def run():
    SAVE.mkdir(exist_ok=True)
    tokens=token_table()
    original=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    expected=pd.DatetimeIndex(original.loc[original.model=="enriched_adaptive","day"].unique()).sort_values()
    total=[]
    nulls=[]
    for parent in PARENTS:
        data=attach(parent,tokens)
        observed=pd.DatetimeIndex(pd.read_csv(DEST/parent/"native_management_days.csv",usecols=["day"],
                                  parse_dates=["day"]).day.unique()).sort_values()
        saved=SAVE/(parent+"_decisions.parquet")
        if saved.is_file():
            log=pd.read_parquet(saved)
        else:
            logs=[]
            with threadpool_limits(limits=1):
                for level in ("clock","current_map","sequence_map","sequence_null"):
                    for update in ("spring_freeze","weekly","daily"):
                        logs.append(gate(data,features(level),level,update))
            log=pd.concat(logs,ignore_index=True)
            log.to_parquet(saved,index=False)
        metrics, controls=summarize(log,parent,expected,observed)
        total.append(metrics)
        nulls.append(controls)
        print(parent, len(data), flush=True)
    pd.concat(total).to_csv(SAVE/"scores.csv",index=False)
    pd.concat(nulls).to_csv(SAVE/"turnover_controls.csv",index=False)


if __name__=="__main__":
    run()
