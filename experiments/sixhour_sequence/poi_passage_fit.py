"""Compare reach, two-sided oscillation and first-side predictions on identical POI decisions."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .dataset import OUT, SNAP
from .poi_quote_risk_fit import FLOOR, PRE
from .poi_quote_risk_excess import block_auc
from .train import Normalizer, geometry


def snapshots():
    history=pd.read_parquet(OUT/"rows.parquet",columns=["id"])
    later=pd.read_parquet(OUT/"forward_all_rows.parquet",columns=["id"])
    old=np.load(OUT/"streams.npz")["snap"]
    new=np.load(OUT/"path_forward_streams.npz")["snap"]
    fixed=pd.DataFrame(np.vstack([old,new]),columns=SNAP,
                       index=pd.Index(pd.concat([history.id,later.id]),name="id"))
    july=pd.read_parquet(OUT/"poi_passage_july_features.parquet").set_index("id")
    fixed.loc[july.index,SNAP]=july[SNAP]
    contact=pd.read_parquet(OUT/"touch_prefixes.parquet").set_index("id")
    contact=contact[contact.contact_state.eq(1)][["touch_"+x for x in SNAP]]
    contact.columns=SNAP
    return dict(initial=fixed,touch=contact)


def features(data):
    full=pd.read_parquet(OUT/"mirror_paths.parquet").set_index("id")
    snaps=snapshots()
    output={}
    for stage,group in data.groupby("stage"):
        g=group.sort_values(["signal","id"]).reset_index(drop=True)
        prev=full.loc[g.id].reset_index()
        old=g.day.lt(FLOOR).to_numpy()
        rest=np.log1p((g.deadline-g.signal)/60e9).to_numpy()
        wall=pd.to_datetime(g.signal,utc=True).dt.tz_convert("America/New_York")
        phase=(wall.dt.hour+wall.dt.minute/60).to_numpy()*np.pi/12.
        clock=np.column_stack([np.sin(phase),np.cos(phase),rest,g.side])
        prior_quotes=np.log1p(g[[*PRE,"spread_now","reversals","spread_changes","gross","efficiency"]].to_numpy())
        data_market=np.column_stack([clock,prior_quotes])
        snap=snaps[stage].loc[g.id,SNAP].to_numpy()
        base=geometry(prev)
        raw={"clock":clock,"quotes":data_market,"poi_flow":np.column_stack([data_market,base,snap])}
        x={name:Normalizer(values,old).transform(values) for name,values in raw.items()}
        output[stage]=(g.set_index("id"),x)
    return output


def task_labels(state):
    known=state>=0
    active=state>0
    both=state>=3
    plus=(state==1)|(state==3)
    return {"any":np.where(known,active,np.nan),"both":np.where(known,both,np.nan),
            "both_given_hit":np.where(active,both,np.nan),
            "plus_first_given_hit":np.where(active,plus,np.nan)}


def learned(features, mask, y):
    selected=y[mask]
    const=float(np.mean(selected)) if len(selected) else np.nan
    if len(np.unique(selected))<2:return np.full(len(y),const)
    regression=LogisticRegression(C=.18,max_iter=500).fit(features[mask],selected)
    return regression.predict_proba(features)[:,1]


def run():
    quotes=pd.read_parquet(OUT/"poi_quote_risk_data.parquet")
    targets=pd.read_parquet(OUT/"poi_passage_targets.parquet")
    representation=features(quotes)
    records=[];predictions=[];census=[];bi=[]
    for (stage,horizon,radius),rows in targets.groupby(["stage","horizon","radius"]):
        g,x=representation[stage]
        sample=rows.set_index("id").loc[g.index]
        assert sample.index.equals(g.index) and np.array_equal(sample.signal,g.signal)
        state=sample.state.to_numpy()
        train=g.day.lt(FLOOR).to_numpy()
        for split,sel in [("all",~train),*[(s,g.split.eq(s).to_numpy() & ~train) for s in g.loc[~train,"split"].unique()]]:
            v=sample.loc[sel]
            durations=(v.end-v.signal)/1e9
            support=v[v.state.ge(0)]
            census.append(dict(stage=stage,horizon=horizon,radius=radius,split=split,proposed=len(v),
                accepted=len(support),short_calendar=v.state.eq(-2).sum(),native_unknown=v.state.eq(-1).sum(),
                capped_by_calendar=support.calendar_capped.sum(),wall_seconds=durations[v.state.ge(0)].median(),
                positive_only=support.state.eq(1).sum(),negative_only=support.state.eq(2).sum(),
                neither=support.state.eq(0).sum(),both_plus_first=support.state.eq(3).sum(),
                both_minus_first=support.state.eq(4).sum()))
        for outcome,y in task_labels(state).items():
            fitted=train & np.isfinite(y)
            past=float(np.nanmean(y[fitted])) if fitted.any() else np.nan
            for mode,featureset in x.items():
                p=learned(featureset,fitted,y)
                cuts=np.nanquantile(p[train],[.25,.75]) if np.isfinite(p[train]).any() else (np.nan,np.nan)
                future=~train
                frame=sample.loc[future,["stage","day","split","horizon","radius","state"]].copy()
                frame["task"]=outcome;frame["model"]=mode;frame["p"]=p[future];frame["actual"]=y[future]
                frame["train_q75"]=cuts[1]
                predictions.append(frame.reset_index())
                for split,sel in [("all",~train),*[(s,g.split.eq(s).to_numpy() & ~train)
                         for s in g.loc[~train,"split"].unique()]]:
                    use=sel & np.isfinite(y) & np.isfinite(p)
                    yy,pr=y[use],p[use]
                    if not len(yy):continue
                    upper=pr>cuts[1];lower=pr<cuts[0]
                    auc=roc_auc_score(yy,pr) if len(np.unique(yy))>1 else np.nan
                    records.append(dict(stage=stage,horizon=horizon,radius=radius,task=outcome,model=mode,
                         split=split,train_labels=int(fitted.sum()),test_labels=len(yy),pos=int(yy.sum()),
                         prevalence=yy.mean(),auc=auc,brier=np.mean((pr-yy)**2),constant_brier=np.mean((past-yy)**2),
                         bottom_n=lower.sum(),bottom_rate=yy[lower].mean() if lower.any() else np.nan,
                         top_n=upper.sum(),top_rate=yy[upper].mean() if upper.any() else np.nan))
                    if split=="all" and radius==3 and horizon in ["sec120","brick6","landmark"] and np.isfinite(auc):
                        days,codes=np.unique(g.loc[use,"day"],return_inverse=True)
                        draws=np.random.default_rng(412911).integers(0,len(days),size=(400,len(days)))
                        bounds=block_auc(codes,yy,pr,draws)
                        lo,hi=np.nanquantile(bounds[1:],[.025,.975])
                        bi.append(dict(stage=stage,horizon=horizon,radius=radius,task=outcome,model=mode,
                            positions=len(yy),days=len(days),auc=bounds[0],lo=lo,hi=hi,replicates=400))
    scores=pd.DataFrame(records)
    series=pd.concat(predictions,ignore_index=True)
    series.to_parquet(OUT/"poi_passage_predictions.parquet",index=False)
    scores.to_csv(OUT/"poi_passage_scores.csv",index=False)
    pd.DataFrame(census).to_csv(OUT/"poi_passage_census.csv",index=False)
    pd.DataFrame(bi).to_csv(OUT/"poi_passage_intervals.csv",index=False)
    one=scores[scores.task.eq("both_given_hit")].set_index(["stage","horizon","radius","split","model"]).test_labels
    two=scores[scores.task.eq("plus_first_given_hit")].set_index(one.index.names).test_labels
    assert one.equals(two)
    (OUT/"poi_passage_pairing.json").write_text(json.dumps(dict(
         same_conditional_denominator_cells=len(one),stored_forecasts=len(series),
         test_days_all_post_march=int(quotes.loc[quotes.day.ge(FLOOR),"day"].nunique()))),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
