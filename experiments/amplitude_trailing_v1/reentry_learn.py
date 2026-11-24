"""Fit and seal an exclusive post-first-exit decision before scoring March/April."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.amplitude_oracle_v1.run import sha256
from .reentry_data import FLOW_FIELDS, HERE


GEOM = ["game_s","remaining_s","width","risk","first_side","gate_signed_pos","origin_position",
        "origin_spread","path_spread","hour_sin","hour_cos"]
HISTORY = ["iterations","center_crossings","width_change","center_shift","outside","path_eff",
           "first_hold_s","first_entry_wait","first_net_r","first_mae_r","first_mfe_r",
           "first_giveback_r","first_stopped","first_target","path_1s","path_3s","path_5s",
           "path_10s","path_20s","path_30s","path_abs_10s","path_abs_30s"]
FLOW = [*FLOW_FIELDS,"flow_known","book_known","flow_age_s"]


def read_parts(base,dates,name):
    frames=[]
    for date in dates:
        p=base/"days"/date/(name+".parquet")
        if p.exists():
            frames.append(pd.read_parquet(p))
    return pd.concat(frames,ignore_index=True).sort_values("origin_ns",kind="stable").reset_index(drop=True)


def states_only(states):
    f=states.loc[states.gate_reason.eq("READY")].copy().reset_index(drop=True)
    if f.origin_ns.duplicated().any() or (f.gate_ns <= f.first_exit_ns).any():
        raise ValueError("Duplicated or noncausal common gate")
    angle=2*np.pi*((f.gate_ns//10**9)%86400)/86400
    f["hour_sin"],f["hour_cos"]=np.sin(angle),np.cos(angle)
    return f


def matrix(states,choices,actions,field):
    wide=choices.pivot(index="origin_ns",columns="action",values=field)
    if set(wide.index)!=set(states.origin_ns) or set(wide.columns)!=set(actions):
        raise ValueError("Incomplete common-gate alternative keys")
    return wide.reindex(index=states.origin_ns,columns=actions).to_numpy()


def feat_names(model):
    return GEOM if model.endswith("_geom") else GEOM+HISTORY+FLOW


def fit_model(name, x, y):
    if name.startswith("ridge"):
        estimator=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                                StandardScaler(),Ridge(alpha=100.))
    else:
        estimator=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=7,min_samples_leaf=40,
                                                l2_regularization=6.,early_stopping=False,
                                                learning_rate=.055,random_state=1811)
    # Four outputs correspond to four executable, mutually exclusive second
    # orders. No fill is a genuine zero. Unknown is a development sensitivity.
    models=[]
    for col in range(1,y.shape[1]):
        target=np.clip(y[:,col],-4.,4.)
        models.append(clone(estimator).fit(x[feat_names(name)],target))
    return models


def predict(models,name,x):
    preds=[np.zeros(len(x))]
    for model in models:
        preds.append(model.predict(x[feat_names(name)]))
    return np.column_stack(preds)


def select(scores,mode,margin):
    n=3 if mode=="same_only" else scores.shape[1]
    ix=np.argmax(scores[:,1:n],axis=1)+1
    return np.where(scores[np.arange(len(ix)),ix]>margin,ix,0)


def score_action(values,ix):
    return values[np.arange(len(ix)),ix]


def criteria(ix,raw,risk):
    v=score_action(raw,ix)
    known=np.isfinite(v)
    adjusted=np.where(known,v,-risk)
    return dict(score=float(adjusted.mean()),n=len(ix),armed=int(np.count_nonzero(ix)),
                unknown=int((~known).sum()),net_known=float(np.nansum(v)))


def prepare(out,base,cfg,dates):
    x=states_only(read_parts(base,dates,"states"))
    choices=read_parts(base,dates,"choices")
    raw=matrix(x,choices,cfg["actions"],"net").astype(float)
    y=np.where(np.isfinite(raw),raw/x.risk.to_numpy()[:,None],-1.)
    cv,score_rows=[],[]
    model_names=cfg["models"]
    for month in cfg["rolling_months"]:
        before=x.date.str.slice(0,7)<month
        fold=x.date.str.startswith(month)
        dev=x.loc[fold]
        best_fixed=np.mean(np.where(np.isfinite(raw[before]),raw[before],-x.loc[before,"risk"].to_numpy()[:,None]),axis=0).argmax()
        for model in model_names:
            models=fit_model(model,x.loc[before],y[before])
            scores=predict(models,model,dev)
            for j,origin in enumerate(dev.origin_ns):
                score_rows.append(dict(month=month,origin_ns=origin,model=model,
                                       **{key:scores[j,k] for k,key in enumerate(cfg["actions"])}))
            for mode in cfg["modes"]:
                for margin in cfg["margins_R"]:
                    ix=select(scores,mode,margin)
                    cv.append(dict(month=month,model=model,mode=mode,margin=margin,
                                   **criteria(ix,raw[fold],dev.risk)))
        for name,arm in [("CANCEL",0),("TRAIN_FIXED",best_fixed)]:
            cv.append(dict(month=month,model=name,mode="control",margin=0.,
                           **criteria(np.full(fold.sum(),arm),raw[fold],dev.risk)))
    scores=pd.DataFrame(score_rows)
    scores.to_parquet(out/"development_oof_scores.parquet",index=False)
    cv=pd.DataFrame(cv)
    cv.to_csv(out/"rolling_validation.csv",index=False)
    avg=cv.groupby(["model","mode","margin"],as_index=False).score.mean()
    # Stable tie order: CASH, fixed arm, simplest model/fewest legal choices.
    order={"CANCEL":-2,"TRAIN_FIXED":-1,**{name:j for j,name in enumerate(model_names)}}
    avg["simplicity"]=avg.model.map(order)
    avg["arm_count"]=avg["mode"].map({"control":0,"same_only":2,"both_sides_exclusive":4})
    avg=avg.sort_values(["score","simplicity","arm_count","margin"],ascending=[False,True,True,False])
    best=avg.iloc[0]
    challenger=avg[avg.model.isin(model_names)].iloc[0]
    sources=model_names
    fitted={name:fit_model(name,x,y) for name in sources}
    fixed_arm=int(np.argmax(np.where(np.isfinite(raw),raw,-x.risk.to_numpy()[:,None]).mean(axis=0)))
    archive=out/"frozen_models.joblib"
    joblib.dump(fitted,archive)
    ch=challenger
    allowed=cfg["actions"][1:3] if ch["mode"]=="same_only" else cfg["actions"][1:]
    diagnostic_margin=float(np.quantile(scores.loc[scores.model.eq(ch.model),allowed].max(axis=1),.85))
    def spec(row):
        return dict(model=row.model,mode=row["mode"],margin=float(row.margin),
                    dev_equal_fold_mean=float(row.score))
    freeze=dict(selected=spec(best),challenger=spec(challenger),forced_margin_R=diagnostic_margin,
                fixed_arm=fixed_arm,train_dates=dates,fit_until=dates[-1],models_sha256=sha256(archive),
                implementation_sha256=sha256(Path(__file__)),config_sha256=sha256(HERE/"reentry_protocol.json"),
                data_protocol_sha256=sha256(base/"protocol.json"),features={name:feat_names(name) for name in sources},
                data_role="March and April were exposed in other historical studies; development assessment")
    (out/"freeze.json").write_text(json.dumps(freeze,indent=2),encoding="utf8")
    return freeze


def decisions(out,base,cfg,freeze,dates):
    all_states=read_parts(base,dates,"states")
    x=states_only(all_states)
    models=joblib.load(out/"frozen_models.joblib")
    scores={name:predict(m,name,x) for name,m in models.items()}
    def apply(spec,margin=None):
        if spec["model"]=="CANCEL":
            return np.zeros(len(x),dtype=int)
        if spec["model"]=="TRAIN_FIXED":
            return np.full(len(x),freeze["fixed_arm"],dtype=int)
        return select(scores[spec["model"]],spec["mode"],spec["margin"] if margin is None else margin)
    policies={name:np.full(len(x),i,dtype=int) for i,name in enumerate(cfg["actions"])}
    policies.update(selected=apply(freeze["selected"]),challenger=apply(freeze["challenger"]),
                    forced_probe=apply(freeze["challenger"],freeze["forced_margin_R"]),
                    train_fixed=np.full(len(x),freeze["fixed_arm"],dtype=int),
                    stop_after_first_loss=np.where(x.first_net<0,0,1))
    # Fixed zero-margin ablations show how feature additions change behaviour.
    for name,s in scores.items():
        policies[name]=select(s,"both_sides_exclusive",0.)
    table=x[["origin_ns","gate_ns","date","first_side","risk","game_s"]].copy()
    for name,ix in policies.items():
        table[name]=np.array(cfg["actions"])[ix]
    table.to_parquet(out/"frozen_decisions.parquet",index=False)
    (out/"decisions_seal.json").write_text(json.dumps(dict(
        sha256=sha256(out/"frozen_decisions.parquet"),freeze=sha256(out/"freeze.json"),
        gates=len(x),dates=dates),indent=2))
    return all_states,x,policies


def evaluate(out,cfg,all_states,x,choices,policies):
    actions=cfg["actions"]
    raw=matrix(x,choices,actions,"net").astype(float)
    stress=matrix(x,choices,actions,"stress_net").astype(float)
    status=matrix(x,choices,actions,"status")
    risk=x.risk.to_numpy()
    first=x.first_net.to_numpy()
    details=[]
    by_date=[]
    ledger=x[["date","origin_ns","gate_ns","game_s","risk","first_net","first_side","iterations"]].copy()
    ledger["month"]=ledger.date.str[:7]
    for name,ix in policies.items():
        v=score_action(raw,ix)
        s=score_action(stress,ix)
        ledger[name+"_net"]=v
        ledger[name+"_stress"]=s
        ledger[name+"_arm"]=np.array(actions)[ix]
        segments={"all":np.ones(len(x),dtype=bool),"March":x.date.str.startswith("2026-03"),
                  "April":x.date.str.startswith("2026-04")}
        for game_s in cfg["game_seconds"]:
            segments[str(game_s)+"s"]=x.game_s==game_s
        for subset,keep in segments.items():
            case=score_action(status,ix)[keep]
            details.append(dict(policy=name,subset=subset,n=int(sum(keep)),armed=int(np.count_nonzero(ix[keep])),
                                complete=int(sum(case=="COMPLETE")),unknown=int((~np.isfinite(v[keep])).sum()),
                                second_net_known=float(np.nansum(v[keep])),
                                game_net_known=float(np.nansum((first+v)[keep])),
                                stress_second_net_known=float(np.nansum(s[keep])),
                                stress_game_net_known=float(np.nansum((first-.2+s)[keep])),
                                minus_R_unknown=float(np.where(np.isfinite(v[keep]),v[keep],-risk[keep]).sum())))
        daily=pd.DataFrame({"date":x.date,"arm":ix!=0,"net":v,"stress":s})
        for date,d in daily.groupby("date"):
            by_date.append(dict(policy=name,date=date,gates=len(d),armed=int(d.arm.sum()),unknown=int(d.net.isna().sum()),
                                second_net_known=float(d.net.sum()),stress_second_net_known=float(d.stress.sum())))
    ledger.to_parquet(out/"evaluation_ledger.parquet",index=False)
    pd.DataFrame(details).to_csv(out/"policy_summary.csv",index=False)
    pd.DataFrame(by_date).to_csv(out/"day_scores.csv",index=False)
    rng=np.random.default_rng(cfg["seed"])
    hours=x.gate_ns//(10**9*3600)
    groups=x.groupby([x.date,x.game_s,hours//4],sort=True).indices.values()
    matches=[]
    for name in ("selected","challenger","forced_probe"):
        ix=policies[name]
        actual=score_action(raw,ix)
        for seed in range(cfg["shuffle_controls"]):
            shuffled=ix.copy()
            for ids in groups:
                shuffled[ids]=ix[rng.permutation(ids)]
            v=score_action(raw,shuffled)
            common=np.isfinite(actual)&np.isfinite(v)
            matches.append(dict(policy=name,replicate=seed,changed=int(sum(shuffled!=ix)),
                                shuffled_net=float(np.nansum(v)),common_n=int(sum(common)),
                                actual_minus_shuffle=float((actual[common]-v[common]).sum())))
    pd.DataFrame(matches).to_csv(out/"matched_controls.csv",index=False)
    coverage=all_states.groupby(["date","origin_reason","first_status","gate_reason"],dropna=False).size()
    coverage.rename("origins").to_csv(out/"coverage.csv")


def run(base,out):
    cfg=json.loads((HERE/"reentry_protocol.json").read_text())
    protocol=json.loads((base/"protocol.json").read_text())
    dates=protocol["dates"]
    train=[d for d in dates if d<cfg["selection_end"]]
    eval_dates=[d for d in dates if d>=cfg["selection_end"]]
    out.mkdir(parents=True,exist_ok=False)
    freeze=prepare(out,base,cfg,train)
    all_states,x,policies=decisions(out,base,cfg,freeze,eval_dates)
    choices=read_parts(base,eval_dates,"choices")
    evaluate(out,cfg,all_states,x,choices,policies)
    files={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out/"receipt.json").write_text(json.dumps(dict(status="COMPLETE",gates=len(x),files=files),indent=2))
    print(json.dumps({"gates":len(x),"selected":freeze["selected"],"challenger":freeze["challenger"]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.base,args.out)
