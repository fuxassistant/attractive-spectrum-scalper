"""Disclosed numerical tie correction using the original trained trees and a separate output directory."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import learn


def predict_choices(bundle, entries):
    """Eight decimals for action utilities; ties select the lowest frozen policy ID (hard first)."""
    x = learn.features(entries)
    n = len(entries)
    chosen = {k:np.full(n,i,dtype=int) for k,i in [
        ("hard",0),("grace",1),("global_train",bundle["global_train"]),
        ("global_selection",bundle["global_selection"])]}
    predictions = {}
    for family,(model,cols,scales) in bundle["models"].items():
        p = (model.predict(x[cols])*scales).reshape(n,len(bundle["ids"]),4)
        predictions[family] = p
        chosen[family+"_net"] = np.round(p[:,:,0],8).argmax(axis=1)
        score = p[:,:,0] - .25*np.maximum(0,p[:,:,1])
        score[:,1:] -= .10
        score[np.round(p[:,:,3]-p[:,0:1,3]+.02,8)<0] = -np.inf
        score[:,0] = 0
        chosen[family+"_guard"] = np.round(score,8).argmax(axis=1)
    chosen["selected_adaptive"] = chosen[bundle["selected_adaptive_role"]]
    chosen["selected_including_fixed"] = chosen[bundle["selected_role"]]
    keys = ["date","split","decision_ns","origin_id","entry_id","side","entry_mode","entry_status","prior_nine_date"]
    meta = entries[keys].copy()
    meta["sequential"] = entries.entry_mode.eq("return") & entries.side.eq(np.where(entries.position_frac.le(.5),1,-1))
    order = ["hard","grace","global_train","geom_net","geom_guard","history_net","history_guard",
             "global_selection","selected_adaptive","selected_including_fixed"]
    return pd.concat([meta.assign(role=r,policy_id=np.where(meta.entry_status.eq(1),chosen[r],0))
                      for r in order],ignore_index=True),predictions


def run(root):
    root = Path(root)
    original, out = root/"learning",root/"learning_v2"
    out.mkdir(exist_ok=False)
    b = joblib.load(original/"model.joblib")
    for model,_,_ in b["models"].values():
        model.named_steps["extratreesregressor"].n_jobs = 1
    # Reselect from fixed original trees, on the original selection dates, using deterministic utilities.
    sel = b["selection_dates"]
    xs,ys = learn.common_matrix(learn.get_entries(root,sel),learn.read_outcomes(root,sel),b["ids"])
    choices,_=predict_choices(b,xs)
    scores = {r:float(learn.mean_by_day(xs,ys[np.arange(len(xs)),g.policy_id.to_numpy(dtype=int),0]))
              for r,g in choices.groupby("role")}
    ranking = ["hard","grace","global_train","global_selection","geom_net","geom_guard","history_net","history_guard"]
    b.update(selection_scores={r:scores[r] for r in ranking},
        selected_role=max(ranking,key=lambda r:round(scores[r],8)),
        selected_adaptive_role=max(ranking[4:],key=lambda r:round(scores[r],8)))
    joblib.dump(b,out/"model.joblib",compress=3)
    old = json.loads((original/"freeze.json").read_text())
    dates = old["evaluation_dates"]
    x=learn.get_entries(root,dates)
    d,_=predict_choices(b,x)
    shuffled = x.sample(frac=1.,random_state=518).assign(future_profit=1e9)
    checks,_ = predict_choices(b,shuffled)
    sort = ["entry_id","role"]
    pd.testing.assert_frame_equal(d.sort_values(sort).reset_index(drop=True),checks.sort_values(sort).reset_index(drop=True))
    d.to_parquet(out/"decisions.parquet",index=False)
    new = {**old,"source_sha256":learn.digest(__file__),"v1_freeze_sha256":learn.digest(original/"freeze.json"),
           "selected_role":b["selected_role"],"selected_adaptive_role":b["selected_adaptive_role"],
           "selection_scores":b["selection_scores"],"model_sha256":learn.digest(out/"model.joblib"),
           "decisions_sha256":learn.digest(out/"decisions.parquet"),"frozen_ns":time.time_ns(),
           "change":"Single-thread predictions and 8-decimal utilities resolve equal actions by frozen arm order; v1 already exposed."}
    (out/"freeze.json").write_text(json.dumps(new,indent=2),encoding="utf-8")
    y=learn.read_outcomes(root,dates)
    ledger=learn._join(d,y)
    ledger.to_parquet(out/"ledger.parquet",index=False)
    counts={r["date"]:r["origins"] for r in json.loads((root/"receipt.json").read_text())["days"] if r["date"] in dates}
    for frame,name in zip(learn.evaluate(ledger,counts),["summary","daily","day_intervals"]):
        frame.to_csv(out/(name+".csv"),index=False)
    learn.permutation_control(d,y).to_csv(out/"matched_control.csv",index=False)
    earlier=pd.read_parquet(original/"decisions.parquet")[sort+["policy_id"]]
    both=d.merge(earlier,on=sort,suffixes=("","_v1"),validate="one_to_one")
    changed=both[both.policy_id.ne(both.policy_id_v1)]
    changed.to_csv(out/"choice_changes.csv",index=False)
    print(len(changed),changed.groupby("role").size().to_dict())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
