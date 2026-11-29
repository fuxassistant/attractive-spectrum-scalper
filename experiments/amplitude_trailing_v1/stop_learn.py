"""Day-block walk-forward choice at the first original stop breach."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import HERE, sha256, write_json
from .stop_state import canonical


GEOM = ["side","is_return","width","iterations","half_crossings","center_crossings","position_frac",
        "low_shift_frac","high_shift_frac","path_efficiency","outside_fraction","ny_local_second"]
PRICE = GEOM+["penetration_R","breach_spread","current_pnl_R","peak_R","giveback_R","elapsed_s",
              "drift_1s","drift_5s","drift_15s","n_quote_rows_1s","n_quote_rows_5s","n_quote_rows_15s"]


def model_predictions(train, test, cfg):
    ok=train.delta.notna()
    tr=train[ok]
    w=(1/tr.groupby("origin_id").entry_id.transform("count")).to_numpy()
    w*=len(w)/w.sum()
    y=tr.delta.clip(*tr.delta.quantile(cfg["winsor_train_percentiles"]).tolist()).to_numpy()
    flow=PRICE+[c for c in train.columns if c.startswith(("book_","depth_top","flow_")) and c!="flow_available_ns"]
    obs={}
    for name in cfg["families"]:
        cols=GEOM if name=="tree_geometry" else flow if name=="tree_flow" else PRICE
        if name=="ridge_price":
            m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                            Ridge(alpha=cfg["ridge_alpha"]))
            m.fit(tr[cols],y,ridge__sample_weight=w)
        else:
            m=HistGradientBoostingRegressor(**cfg["tree"]).fit(tr[cols],y,sample_weight=w)
        obs[name]=m.predict(test[cols])
    return pd.DataFrame(obs,index=test.index)


def predictions(states, dates, cfg, frozen=False):
    seq=[]
    for split in ("selection","evaluation"):
        if split=="selection" and frozen: continue
        use=[d for d in dates if ("2026-02-01"<=d<"2026-03-01" if split=="selection" else d>="2026-03-01")]
        for i in range(0,len(use),5):
            block=use[i:i+5]
            stop="2026-03-01" if frozen else block[0]
            tr=states[states.date<stop]
            te=states[states.date.isin(block)]
            p=model_predictions(tr,te,cfg)
            p["fit_before"]=stop
            seq.append(p)
    return pd.concat(seq).sort_index()


def actions(frame,cfg):
    acts={"hard":np.zeros(len(frame),bool),"grace":np.ones(len(frame),bool)}
    for key in cfg["families"]:
        for threshold in cfg["margins_usd"]:
            acts[f"{key}@{threshold:.2f}"]=frame[key].to_numpy()>threshold
    return acts


def summary(daily):
    d=np.asarray(daily,float)
    stdev=float(np.std(d,ddof=1)) if len(d)>1 else 0.
    samples=np.random.default_rng(5871).choice(d,size=(1500,len(d)),replace=True).sum(axis=1)
    return dict(sum_delta=float(np.sum(d)),mean_day=float(np.mean(d)),se_day=stdev/np.sqrt(len(d)),
                lcb_score=float(np.mean(d)-stdev/np.sqrt(len(d))),positive_days=int(np.sum(d>1e-8)),
                negative_days=int(np.sum(d< -1e-8)),ci_lo=float(np.quantile(samples,.025)),
                ci_hi=float(np.quantile(samples,.975)),worst_day=float(d.min()),days=len(d))


def score_actions(df, roster, cfg):
    use=df[df.canonical&df.delta.notna()]
    rows=[]
    for model, action in actions(use,cfg).items():
        d=pd.Series(np.where(action,use.delta,0.),index=use.index).groupby(use.date).sum().reindex(roster,fill_value=0)
        rows.append(dict(model=model,known_breaches=len(use),grace_count=int(action.sum()),**summary(d)))
    return pd.DataFrame(rows)


def comparison(df, payoffs, roster, parent_study, selected, cfg):
    es=pd.read_parquet(parent_study/"entries.parquet")
    yy=pd.read_parquet(parent_study/"outcomes.parquet",filters=[("policy_id","=",0)],
                       columns=["entry_id","status","net"])
    es=es.merge(yy,on="entry_id",validate="1:1")
    es=es[(es.split=="evaluation") & (es.entry_id%4==es.origin_id.map(canonical))]
    d=df[(df.split=="evaluation")&df.canonical].copy()
    d["choose_grace"]=actions(d,cfg)[selected]
    roster_idx=pd.Index(roster,name="date")
    summaries=[]
    primary_daily=None
    primary_ids=None
    for (fraction,latency),group in payoffs[payoffs.date.isin(roster)].groupby(["target_fraction","latency_ms"]):
        raw=group.pivot(index="entry_id",columns="guard",values="net")
        bs=d.set_index("entry_id").join(raw,how="left")
        for name,*_ in cfg["guards"]:
            # UNKNOWN is paired out and reported. Pre-branch paths stay on the original baseline.
            known=bs.hard.notna() & bs[name].notna()
            apply=bs.choose_grace & known
            effect=(bs[name]-bs.hard).where(apply,0.)
            by_date=effect.groupby(bs.date).sum().reindex(roster_idx,fill_value=0.)
            # Comparing capacity-matched alternatives across stressed guards does not
            # change the baseline target/latency outside the realised branch.
            es_idx=es.set_index("entry_id")
            base=es_idx.net.copy()
            base.loc[bs.index]=bs.hard
            base.loc[bs.index[~known]]=np.nan
            active=base.add(effect,fill_value=0.).where(base.notna())
            baselines=base.groupby(es_idx.date).sum().reindex(roster_idx,fill_value=0)
            actual=active.groupby(es_idx.date).sum().reindex(roster_idx,fill_value=0)
            summaries.append(dict(target_fraction=fraction,latency_ms=latency,comparator=name,
                unknown_pairs=int((~known).sum()),grace_count=int(apply.sum()),canonical_eligible_slots=len(es),
                unconditional_known_base_net=float(baselines.sum()),unconditional_known_policy_net=float(actual.sum()),
                unknown_nonbranch=int(es[(es.status==2)&~es.entry_id.isin(bs.index)].shape[0]),
                **summary(by_date)))
            if fraction==.5 and latency==100 and name=="primary":
                primary_daily=pd.DataFrame(dict(delta=by_date,hard_net=baselines,policy_net=actual))
                primary_ids=bs.reset_index()[["entry_id","date","side","entry_ns","breach_ns","choose_grace",
                                             "hard","primary","prior_nine_date"]].copy()
    return pd.DataFrame(summaries),primary_daily,primary_ids


def matched_control(d):
    known=d.dropna(subset=["hard","primary"]).reset_index(drop=True)
    delta=(known.primary-known.hard).to_numpy()
    choice=known.choose_grace.to_numpy()
    group_indices=list(known.groupby(["date","side"]).indices.values())
    rng=np.random.default_rng(4929)
    values=[]
    for j in range(200):
        alt=np.zeros(len(choice),bool)
        for ix in group_indices:
            alt[ix]=rng.permutation(choice[ix])
        values.append(float(delta[alt].sum()))
    return dict(real=float(delta[choice].sum()),median=float(np.median(values)),
                low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)),
                not_worse_than=int(np.sum(delta[choice].sum()>=np.array(values)-1e-8)),draws=len(values))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    cfg=json.loads((a.run/"protocol.json").read_text())
    rec=json.loads((a.run/"receipt.json").read_text());dates=rec["dates"]
    x=pd.read_parquet(a.run/"states.parquet").set_index("entry_id",drop=False)
    y=pd.read_parquet(a.run/"payoffs.parquet")
    g=y[(y.target_fraction==.5)&(y.latency_ms==100)].pivot(index="entry_id",columns="guard",values="net")
    x["delta"]=g.primary-g.hard
    feb=[d for d in dates if "2026-02-01"<=d<"2026-03-01"]
    mar=[d for d in dates if d>="2026-03-01"]
    a.out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=1):
        preds=predictions(x,dates,cfg)
        frozen=predictions(x,dates,cfg,True)
    df=x.join(preds).loc[preds.index].copy()
    s=score_actions(df[df.split=="selection"],feb,cfg)
    selected=s.loc[s.lcb_score.idxmax(),"model"]
    bestlearn=s[~s.model.isin(["hard","grace"])].sort_values("lcb_score",ascending=False,kind="stable").iloc[0].model
    selected_static=s[s.model.isin(["hard","grace"])].sort_values("lcb_score",ascending=False,kind="stable").iloc[0].model
    ev=score_actions(df[df.split=="evaluation"],mar,cfg)
    fixed_eval=score_actions(x.join(frozen).loc[frozen.index],mar,cfg)
    s.to_csv(a.out/"selection.csv",index=False);ev.to_csv(a.out/"evaluation.csv",index=False)
    fixed_eval.to_csv(a.out/"frozen_at_march.csv",index=False)
    df.reset_index(drop=True).to_parquet(a.out/"predictions.parquet",index=False)
    stats={}
    for tag,model in dict(chosen=selected,learned=bestlearn,fixed=selected_static).items():
        stress,daily,picked=comparison(df,y,mar,a.run.parent,model,cfg)
        stress.to_csv(a.out/(tag+"_stress.csv"),index=False)
        daily.to_csv(a.out/(tag+"_daily.csv"))
        picked.to_parquet(a.out/(tag+"_actions.parquet"),index=False)
        stats[tag]=dict(model=model,control=matched_control(picked),
                        primary=stress[(stress.target_fraction==.5)&(stress.latency_ms==100)&
                                       (stress.comparator=="primary")].iloc[0].to_dict())
    details={}
    for key,dateset in [("selection",feb),("evaluation",mar)]:
        curr=x[x.date.isin(dateset)]
        known=curr.dropna(subset=["delta"])
        details[key]=dict(breaches=len(curr),common_known=len(known),canonical=int(curr.canonical.sum()),
                          book_known=float(curr.book_known.mean()),flow_known_5s=float(curr.flow_known_5s.mean()),
                          signed_mean_delta=float(known.delta.mean()),median_delta=float(known.delta.median()),
                          improved=int((known.delta>1e-8).sum()),worsened=int((known.delta< -1e-8).sum()),
                          unchanged=int((abs(known.delta)<=1e-8).sum()))
    write_json(a.out/"report.json",dict(status="COMPLETE",protocol_sha256=sha256(a.run/"protocol.json"),
        code_sha256=sha256(Path(__file__)),states_sha256=rec["tables_sha256"]["states"],choices=stats,support=details))


if __name__=="__main__":
    main()
