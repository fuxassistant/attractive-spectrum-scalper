"""Date-purged walk-forward treatment-effect models for a first live profit gate.

Search reads only pre-March days. Evaluation is a separate invocation after freeze.
The unit is a filled tagged plan. A deterministic single-entry organizer is also
scored across six non-overlapping clock offsets, with each offset its own account.
"""
import argparse
import hashlib
import itertools
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor

from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

ARMS=["hard","breakeven","tight","medium","wide","lock_quarter","delayed"]
GEOM=["scale_s","target_frac","side","width","relative_position","spread","iterations",
      "center_crossings","center_shift","width_change","outside","path_efficiency"]
LIVE=["live_age","entry_delay","live_net_r","live_adverse_r","target_left_r"]
PATH=["path_1s","path_3s","path_5s","path_10s","path_20s","path_30s","path_abs_10s","path_abs_30s","path_spread"]
BOOK=["book_imb","flow_5","flow_30","flow_activity","flow_unknown","book_depth","book_size",
      "book_add","book_remove","book_matched"]
FEATURES={"geometry":GEOM+LIVE,"path":GEOM+LIVE+PATH,"flow":GEOM+LIVE+BOOK,"full":GEOM+LIVE+PATH+BOOK}
FOLDS=[("2025-12-01","2026-01-01"),("2026-01-01","2026-02-01"),("2026-02-01","2026-03-01")]


def load(study,eval_days=False):
    paths=[p for p in sorted((study/"days").glob("*.parquet")) if (p.stem>="2026-03-01")==eval_days]
    if not paths or not (study/"complete.json").is_file():
        raise ValueError("Incomplete upstream corpus")
    parts=[]
    for p in paths:
        frame=pd.read_parquet(p)
        parts.append(frame.loc[frame.gate_ns.ge(0)].copy())
    frame=pd.concat(parts,ignore_index=True)
    frame["date_id"]=pd.factorize(frame.date,sort=True)[0]
    frame["nearest"]=(frame.relative_position.le(.5)&
                      ~(frame.relative_position.eq(.5)&frame.side.eq(-1)))
    frame["organizer"]=frame.nearest & frame.scale_s.eq(360)&frame.target_frac.eq(.85)
    frame["phase"]=((frame.origin_ns//10**9 - (8*3600+15*60))//120)%6
    return frame


def arrays(frame):
    return tuple(frame[[m+"_"+a for a in ARMS]].to_numpy(dtype=float) for m in ["net","dd","mae"])


def candidates():
    # Interleave representations and objectives in balanced waves. Each candidate is
    # completed across all calendar folds before its performance can enter selection.
    specs=[]
    for family,depth,iterations,leaf in [
        ("cat",4,120,28),("extra",8,120,60),("cat",3,300,40),("cat",6,220,40),
        ("extra",12,200,18),("cat",5,400,40),("cat",7,350,50),("extra",16,360,45),
        ("cat",4,600,30),("cat",6,650,40),("cat",8,350,70),("extra",9,500,100)]:
        for objective,features in itertools.product(["net","safe","scaled","trimmed"],["geometry","full","path","flow"]):
            specs.append(dict(id=len(specs),family=family,depth=depth,iterations=iterations,
                              leaf=leaf,objective=objective,features=features))
    return specs


def fit(train,spec):
    net,dd,mae=arrays(train)
    known=np.isfinite(net).all(1)&np.isfinite(dd).all(1)
    work=train.loc[known]
    delta=net[known,1:]-net[known,:1]
    risk=work.risk.to_numpy()[:,None]
    if spec["objective"]=="safe":
        delta=delta+.20*(dd[known,:1]-dd[known,1:])+.15*(mae[known,:1]-mae[known,1:])
    if spec["objective"]=="trimmed":
        delta=np.clip(delta,-2*risk,2*risk)
    if spec["objective"]=="scaled":
        delta=delta/risk
    x=work[FEATURES[spec["features"]]].fillna(-1000).to_numpy(dtype="float32")
    # All outcomes from a date together carry equal total weight.
    counts=work.groupby("date").date.transform("size").to_numpy()
    weights=np.mean(counts)/counts
    if spec["family"]=="cat":
        model=CatBoostRegressor(loss_function="MultiRMSE",iterations=spec["iterations"],
                   depth=spec["depth"],learning_rate=.045,l2_leaf_reg=8,verbose=False,
                   allow_writing_files=False,thread_count=3,random_seed=483)
    else:
        model=ExtraTreesRegressor(n_estimators=spec["iterations"],max_depth=spec["depth"],
                   min_samples_leaf=spec["leaf"],max_features=.75,n_jobs=3,random_state=483)
    model.fit(x,delta,sample_weight=weights)
    return model


def scores(model,work,spec):
    x=work[FEATURES[spec["features"]]].fillna(-1000).to_numpy(dtype="float32")
    pred=np.round(model.predict(x),7)
    if spec["objective"]=="scaled":
        pred*=work.risk.to_numpy()[:,None]
    return np.column_stack([np.zeros(len(work)),pred])


def selected(scores_,margin):
    choice=scores_.argmax(axis=1)
    choice[scores_.max(axis=1)<=margin]=0
    return choice


def daily(work,choice):
    net,dd,mae=arrays(work)
    ind=np.arange(len(choice))
    pnl=net[ind,choice]
    valid=np.isfinite(pnl)&np.isfinite(net[:,0])
    # Zero fallback for the sum is only a known subtotal. Unknown count is exported.
    d=pd.DataFrame({"date":work.date.to_numpy(),"organizer":work.organizer.to_numpy(),
         "phase":work.phase.to_numpy(),"delta":np.where(valid,pnl-net[:,0],np.nan),
         "net":pnl,"active":choice!=0,"unknown":~valid,"known":valid,
         "dd_saved":dd[:,0]-dd[ind,choice],"mae_saved":mae[:,0]-mae[ind,choice],
         "hard":net[:,0],"n":1})
    grouped=d.groupby(["date","organizer","phase"],as_index=False).sum(numeric_only=True)
    return grouped


def balanced_score(rows):
    daily_rows=rows[rows.organizer].groupby("date").sum(numeric_only=True)
    conditional=daily_rows.delta/daily_rows.known.clip(lower=1)
    return float(conditional.mean()-.5*conditional.std()/np.sqrt(max(len(conditional),1)))


def search(study,out,stop_utc,limit):
    from threadpoolctl import threadpool_limits
    out.mkdir(parents=True,exist_ok=True)
    protocol={"code":sha256(Path(__file__)),"data":sha256(study/"complete.json"),"folds":FOLDS,
              "specs":candidates(),"margins":[0.,.04,.12],"stop_utc":stop_utc}
    fn=out/"protocol.json"
    if fn.exists() and json.loads(fn.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError("Training batch differs from frozen protocol")
    write_json(fn,protocol)
    frame=load(study)
    folds=[(frame[frame.date<start],frame[(frame.date>=start)&(frame.date<end)]) for start,end in FOLDS]
    deadline=pd.Timestamp(stop_utc)
    for spec in candidates()[:limit]:
        if pd.Timestamp.now(tz="UTC")>=deadline:
            break
        artifact=out/f"trial_{spec['id']:03d}.csv"
        if artifact.exists():
            continue
        timer=time.perf_counter()
        pieces=[]
        for train,work in folds:
            with threadpool_limits(3):
                model=fit(train,spec)
                pred=scores(model,work,spec)
            for margin in protocol["margins"]:
                pieces.append(daily(work,selected(pred,margin)).assign(margin=margin))
        result=pd.concat(pieces,ignore_index=True)
        temp=artifact.with_suffix(".partial")
        result.to_csv(temp,index=False)
        os.replace(temp,artifact)
        print(spec["id"],spec["family"],spec["objective"],spec["features"],round(time.perf_counter()-timer,1),
              round(balanced_score(result[result.margin==0]),5),flush=True)


def freeze(study,out):
    protocol=json.loads((out/"protocol.json").read_text())
    if protocol["code"]!=sha256(Path(__file__)):
        raise ValueError("Search implementation changed")
    ranking=[]
    for path in sorted(out.glob("trial_*.csv")):
        trial=pd.read_csv(path)
        for margin,g in trial.groupby("margin"):
            ranking.append({"id":int(path.stem[-3:]),"margin":float(margin),"score":balanced_score(g)})
    if not ranking:
        raise ValueError("No completed search trials")
    ranks=pd.DataFrame(ranking).sort_values(["score","id","margin"],ascending=[False,True,False])
    ranks.to_csv(out/"development_ranking.csv",index=False)
    best=ranks.iloc[0]
    spec=protocol["specs"][int(best.id)]
    policy={"spec":spec,"margin":float(best.margin),"use_hard_when_lower_bound_nonpositive":True,
            "deploy_adaptive":bool(best.score>0),"development_score":float(best.score),
            "completed_trials":ranks.id.nunique(),"rank_sha256":sha256(out/"development_ranking.csv")}
    write_json(out/"freeze.json",policy)
    return policy


def evaluate(study,out):
    if (out/"evaluation_ledger.parquet").exists():
        raise ValueError("Evaluation already opened")
    if not (out/"freeze.json").exists():
        freeze(study,out)
    policy=json.loads((out/"freeze.json").read_text())
    spec=policy["spec"]
    train=load(study)
    model=fit(train,spec)
    if spec["family"]=="cat":
        model.save_model(str(out/"model.cbm"))
    else:
        import joblib
        joblib.dump(model,out/"model.joblib",compress=2)
    test=load(study,eval_days=True)
    pred=scores(model,test,spec)
    best=selected(pred,policy["margin"])
    average=arrays(train)[0]
    common=np.isfinite(average).all(1)
    fixed=int(np.argmax(np.mean(average[common],axis=0)))
    choices={"hard":np.zeros(len(test),int),"fixed":np.full(len(test),fixed),
             "best_development":best,"selected":best if policy["deploy_adaptive"] else np.zeros(len(test),int)}
    seals=test[["date","origin_ns","gate_ns","scale_s","target_frac","side","organizer","phase"]].copy()
    for name,ch in choices.items():
        seals[name]=ch
    seals.to_parquet(out/"evaluation_decisions.parquet",index=False)
    all_daily=[]
    net,dd,mae=arrays(test)
    for name,ch in choices.items():
        all_daily.append(daily(test,ch).assign(role=name))
        ij=np.arange(len(ch)),ch
        seals["net_"+name]=net[ij]
        seals["dd_"+name]=dd[ij]
    seals.to_parquet(out/"evaluation_ledger.parquet",index=False)
    pd.concat(all_daily,ignore_index=True).to_csv(out/"evaluation_days.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["search","freeze","evaluate"])
    parser.add_argument("study",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--stop-utc",default="2026-11-18T10:38:00Z")
    parser.add_argument("--limit",type=int,default=192)
    a=parser.parse_args()
    if a.mode=="search":
        search(a.study,a.out,a.stop_utc,a.limit)
    elif a.mode=="freeze":
        print(freeze(a.study,a.out))
    else:
        evaluate(a.study,a.out)
