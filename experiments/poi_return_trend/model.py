"""Train frozen, stage-specific probability models and score them on later GC dates."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parents[2] / "research_results/poi_return_trend"
CAL_START = pd.Timestamp("2026-04-01",tz="UTC").value


@dataclass(frozen=True)
class Study:
    stage: str
    label: str
    positive: str
    negative: str


STUDIES = {
    "arrive":Study("origin","approach_status","TOUCH","MISS"),
    "pass":Study("touch","depart_status","PASS","BOUNCE"),
    "revisit":Study("depart","return_status","RETURN","NO_RETURN"),
    "loss":Study("return","hold_status","FAIL","HOLD"),
}


def observed(x, spec):
    values = x[spec.label].map({spec.positive:1.,spec.negative:0.})
    return values.where(x[f"{spec.stage}_ns"] >= 0)


def direction(x, spec):
    # The positive outcome points through the original level on approach,
    # back to (and then through) it after departure.
    return -x.depart_side if spec.stage in ("depart","return") else x.side


def signed_log(v):
    return np.sign(v)*np.log1p(v.abs())


def trends(x, spec, name):
    group = pd.DataFrame(index=x.index)
    for v in ("gap_usd","slope5_usd"):
        raw = x[f"{spec.stage}_{name}_{v}"] * direction(x,spec)
        group[f"{name}_{v}"] = signed_log(raw)
    return group


def geometry(x, spec):
    stage = spec.stage
    clock = x[f"{stage}_ns"]
    f = pd.DataFrame(index=x.index)
    for col in ("kind","source","phase"):
        f[col] = x[col].fillna("MISSING").astype(str)
    f["side"] = x.side
    f["distance"] = signed_log(x.distance)
    if stage != "origin":
        f["offset_inside_or_beyond_band"] = (x[f"{stage}_mid"]-x.center)*direction(x,spec)
    f["age_min"] = np.log1p((clock-x.published_ns).clip(lower=0)/60e9)
    f["time_left_min"] = np.log1p((x.deadline_ns-clock).clip(lower=0)/60e9)
    for col in ("prior_days","prior_births","prior_60m_visits","prior_60m_dwell_s"):
        f[col] = np.log1p(x[col].clip(lower=0))
    for col in ("approach_1m","approach_5m"):
        f[col] = signed_log(x[col])
    for col in ("move1_usd","move5_usd"):
        f[col] = signed_log(x[f"{stage}_{col}"]*direction(x,spec))
    f["range5"] = np.log1p(x[f"{stage}_range5_usd"].clip(lower=0))
    f["eff5"] = x[f"{stage}_eff5"].abs()
    if stage != "origin":
        f["time_to_first_touch_s"] = np.log1p((x.touch_ns-x.origin_ns)/1e9)
    if stage != "origin":
        for col in ("approach_1m","approach_5m"):
            f["recent_"+col] = signed_log(x[stage+"_"+col])
    if stage in ("depart","return"):
        f["direction_after_departure"] = x.side*x.depart_side
        f["time_touch_to_depart_s"] = np.log1p(x.depart_elapsed_s)
    if stage == "return":
        f["time_depart_to_return_s"] = np.log1p(x.return_elapsed_s)
        f["excursion_usd"] = np.log1p(x.return_max_excursion)
    return f


def fit_predict(features, y, train):
    cats = features.select_dtypes(include=["object","string"]).columns.tolist()
    numeric = [c for c in features if c not in cats]
    pre = ColumnTransformer([
        ("numbers",make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler()),numeric),
        ("categories",OneHotEncoder(handle_unknown="ignore"),cats),
    ])
    estimator = make_pipeline(pre,LogisticRegression(C=.25,solver="lbfgs",max_iter=400))
    estimator.fit(features.loc[train],y.loc[train].astype(int))
    return estimator.predict_proba(features)[:,1]


def block_ci(days, values):
    """Resample pairs of adjacent full calendar weeks; statistic is event-weighted."""
    s = pd.Series(np.asarray(values), index=pd.to_datetime(np.asarray(days)))
    weekly = s.resample("W-SUN").agg(["sum","count"]).to_numpy()
    n = len(weekly)
    if n < 3:
        return np.nan,np.nan
    draws = np.random.default_rng(20261129).integers(n,size=(3000,(n+1)//2,1))
    ids = ((draws+np.array([0,1]))%n).reshape(3000,-1)[:,:n]
    sets = weekly[ids].sum(axis=1)
    good = sets[:,1]>0
    return tuple(np.quantile(sets[good,0]/sets[good,1],[.025,.975]))


def descriptive_contrasts(events,out):
    """Rate differences, sampling the same blocks for both families of levels."""
    contrasts = []
    for (split,bank),group in events.groupby(["split","bank"]):
        for task,spec in STUDIES.items():
            y = observed(group,spec)
            pairs = [("dwell-low",group.kind.eq("dwell"),group.kind.eq("low")),
                     ("high-low",group.kind.eq("high"),group.kind.eq("low")),
                     ("repeated-untouched",group.prior_60m_visits.ge(2),group.prior_60m_visits.eq(0))]
            for name,a,b in pairs:
                measured = y.notna()
                frame = pd.DataFrame({"a":y.where(a,0),"an":a&measured,"b":y.where(b,0),"bn":b&measured})
                frame.index = pd.to_datetime(group.day.to_numpy())
                weekly = frame.resample("W-SUN").sum().to_numpy()
                n = len(weekly)
                draws = np.random.default_rng(20261129).integers(n,size=(3000,(n+1)//2,1))
                ids = ((draws+np.array([0,1]))%n).reshape(3000,-1)[:,:n]
                vals = weekly[ids].sum(axis=1)
                vals = vals[(vals[:,1]>0)&(vals[:,3]>0)]
                if not len(vals):
                    continue
                point = y[a].mean()-y[b].mean()
                dist = vals[:,0]/vals[:,1]-vals[:,2]/vals[:,3]
                lo,hi = np.quantile(dist,[.025,.975])
                contrasts.append(dict(split=split,bank=bank,task=task,contrast=name,
                    left_n=int(y[a].count()),right_n=int(y[b].count()),weeks=n,
                    left_rate=y[a].mean(),right_rate=y[b].mean(),rate_difference=point,low=lo,high=hi))
    pd.DataFrame(contrasts).to_csv(out/"level_rate_contrasts.csv",index=False)


def evaluate_panel(events, out, use_utc):
    names = ["sma20","vwap20"] + (["vwap_utc"] if use_utc else [])
    suffix = "" if use_utc else "_rolling"
    metrics, paired, prevalence, coverage, predictions = [],[],[],[],[]
    for task,spec in STUDIES.items():
        for bank, rows in events.groupby("bank"):
            valid_stage = rows[f"{spec.stage}_ns"]>=0
            for (split,label),g in rows[valid_stage].groupby(["split",spec.label]):
                coverage.append(dict(task=task,bank=bank,split=split,outcome=label,n=len(g),days=g.day.nunique()))
            y = observed(rows,spec)
            avail = rows[y.notna()].copy()
            # Show prevalence before imposing the indicator common-support requirement.
            visits = avail.prior_60m_visits
            groupings = {
                "kind":avail.kind,"source":avail.source,"phase_at_origin":avail.phase,
                "kind_and_side":avail.kind+"_"+avail.side.map({1:"from_below",-1:"from_above"}),
                "prior_distinct_days":np.where(avail.prior_days>1,"2plus","1"),
                "prior_60m_visits":np.select([visits.isna(),visits.eq(0),visits.eq(1)],
                                              ["UNKNOWN","0","1"],default="2plus"),
                "initial_distance":pd.cut(avail.distance,[0,3,5,8,np.inf],right=True).astype(str),
                "remaining_min":pd.cut((avail.deadline_ns-avail[f"{spec.stage}_ns"])/60e9,
                                       [0,15,60,np.inf],right=True).astype(str),
            }
            if spec.stage in ("depart","return"):
                groupings["previous_exit"] = avail.depart_status
            for grouping, labels in groupings.items():
                for (split,value), g in avail.groupby([avail.split,labels]):
                    prevalence.append(dict(task=task,bank=bank,split=split,group=grouping,value=value,
                                           n=len(g),days=g.day.nunique(),positive=y.loc[g.index].sum(),
                                           rate=y.loc[g.index].mean()))
            raw = {model:trends(avail,spec,model) for model in names}
            # Each model is fitted and evaluated on the same feature-supported events.
            # Keep a separate support count for rows with missing indicators.
            good = pd.concat(raw.values(),axis=1).notna().all(axis=1)
            for split,g in avail.groupby("split"):
                coverage.append(dict(task=task,bank=bank,split=split,outcome="COMMON_TREND_SUPPORT",
                    n=int(good.loc[g.index].sum()),days=g.loc[good.loc[g.index],"day"].nunique()))
            x = avail[good]
            if x.empty:
                continue
            y_known = y.loc[x.index]
            train = x.split.eq("train") & x.deadline_ns.lt(CAL_START)
            if y_known.loc[train].nunique()!=2:
                continue
            base = geometry(x,spec)
            variants = {"geometry":[], "sma":["sma20"], "rolling_vwap":["vwap20"], "all_lines":list(raw)}
            if use_utc:
                variants["day_vwap"] = ["vwap_utc"]
            p = pd.DataFrame(index=x.index)
            p["prior"] = float(y_known[train].mean())
            p["no_level_identity"] = fit_predict(base.drop(columns=["kind","source"]),y_known,train)
            motion = [k for k in base if "approach" in k or k in ("move1_usd","move5_usd","range5","eff5")]
            p["no_recent_motion"] = fit_predict(base.drop(columns=motion),y_known,train)
            for name, groups in variants.items():
                f = pd.concat([base]+[raw[k].loc[x.index] for k in groups],axis=1)
                p[name] = fit_predict(f,y_known,train)
            predictions.append(pd.concat([x[["event_id","day","split","bank"]].assign(task=task,y=y_known),p],axis=1))
            for split, g in x.groupby("split"):
                idx = g.index
                actual = y_known.loc[idx]
                b = (p.loc[idx].subtract(actual,axis=0))**2
                for model in p:
                    prob = p.loc[idx,model]
                    metrics.append(dict(task=task,bank=bank,split=split,model=model,n=len(g),days=g.day.nunique(),
                        positive=int(actual.sum()),rate=actual.mean(),mean_p=prob.mean(),brier=b[model].mean(),
                        auc=roc_auc_score(actual,prob) if actual.nunique()==2 else np.nan,
                        logloss=log_loss(actual,prob,labels=[0,1])))
                if split == "train":
                    continue
                for name, control in [("geometry","prior"),("geometry","no_level_identity"),
                                      ("geometry","no_recent_motion"),("sma","geometry"),("rolling_vwap","geometry"),
                                      ("day_vwap","geometry"),("all_lines","geometry"),("all_lines","sma")]:
                    if name not in p:
                        continue
                    diff = b[control] - b[name]
                    lo,hi = block_ci(g.day,diff)
                    paired.append(dict(task=task,bank=bank,split=split,model=name,control=control,
                        n=len(diff),days=g.day.nunique(),brier_gain=diff.mean(),low=lo,high=hi,
                        equal_day_gain=diff.groupby(g.day).mean().mean()))
                for name,fr in raw.items():
                    gap,slope = fr.loc[idx].to_numpy().T
                    orientation = np.select([(gap>0)&(slope>0),(gap<0)&(slope<0)],["BOTH_TOWARD","BOTH_AWAY"],default="MIXED")
                    for value,h in g.groupby(orientation):
                        prevalence.append(dict(task=task,bank=bank,split=split,group=name+"_aligned",value=value,
                            n=len(h),days=h.day.nunique(),positive=actual.loc[h.index].sum(),rate=actual.loc[h.index].mean()))
    for file, records in (("model_metrics",metrics),("model_paired",paired),("model_groups",prevalence),("model_support",coverage)):
        pd.DataFrame(records).to_csv(out/(file+suffix+".csv"),index=False)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_parquet(out/("model_predictions"+suffix+".parquet"),index=False)


def run(out=OUT):
    events = pd.read_parquet(out/"enriched.parquet")
    if events.event_id.duplicated().any():
        raise ValueError("nonunique event_id")
    descriptive_contrasts(events,out)
    with threadpool_limits(limits=1):
        for use_utc in (False,True):
            evaluate_panel(events,out,use_utc)
    verification = {}
    for suffix in ("_rolling",""):
        path = out/("model_predictions"+suffix+".parquet")
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        if frame.duplicated(["event_id","task"]).any():
            raise ValueError("duplicate forecast")
        metrics = pd.read_csv(out/("model_metrics"+suffix+".csv"))
        max_error = 0.
        for (part,bank,task), group in frame.groupby(["split","bank","task"]):
            idx = metrics[(metrics.split==part)&(metrics.bank==bank)&(metrics.task==task)]
            for row in idx.itertuples():
                prob = group[row.model]
                if not (prob.between(0,1).all() and len(group)==row.n):
                    raise ValueError("invalid scored population")
                max_error = max(max_error, abs(row.brier - (prob-group.y).pow(2).mean()))
        if max_error > 1e-12:
            raise ValueError("Brier mismatch")
        verification["rolling" if suffix else "with_utc"] = dict(
            events_scored=len(frame),score_rows=len(metrics),max_brier_error=max_error)
    (out/"model_verification.json").write_text(json.dumps(verification,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
