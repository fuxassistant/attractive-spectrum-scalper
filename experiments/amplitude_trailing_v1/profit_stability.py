"""Pre-March selection stability from already-generated WFV trial receipts.

Each candidate has one realized paired delta per organizer/date, matching
the original fold objective. The synchronous sign diagnostic tests a
conditional symmetric-effect null; it is not a model of exchange price.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .verify import _sha


def score_columns(values):
    n=len(values)
    if n<2:
        raise ValueError("At least two matched days required")
    return np.mean(values,axis=0)-.5*np.std(values,axis=0,ddof=1)/np.sqrt(n)


def simultaneous_max(values,dates,blocks="week",draws=3999):
    dates=pd.DatetimeIndex(dates)
    labels = dates.to_period("W-SUN").astype(str) if blocks=="week" else dates.astype(str)
    groups,indices = np.unique(labels,return_inverse=True)
    totals=np.zeros((len(groups),values.shape[1]))
    np.add.at(totals,indices,values)
    n=len(values)
    squares=(values**2).sum(axis=0)
    observed=score_columns(values)
    best=int(np.argmax(observed))
    rnd=np.random.default_rng(33957)
    maxima=[]
    exceed_fixed=0
    exhaustive= len(groups)<=15 and 2**len(groups)<=32768
    count=2**len(groups) if exhaustive else draws
    for start in range(0,count,512):
        size=min(512,count-start)
        if exhaustive:
            mask=np.arange(start,start+size,dtype=np.uint64)[:,None]
            signs=((mask>>np.arange(len(groups),dtype=np.uint64))&1).astype(float)*2.-1.
        else:
            signs=rnd.choice([-1.,1.],size=(size,len(groups)))
        with threadpool_limits(limits=1):
            sums=signs@totals
        means=sums/n
        se=np.sqrt(np.maximum(0.,squares[None,:]-sums**2/n)/((n-1)*n))
        scores=means-.5*se
        maxima.extend(np.maximum(0.,scores.max(axis=1)).tolist())
        exceed_fixed+=int(np.count_nonzero(scores[:,best]>=observed[best]-1e-12))
    target=max(0.,observed[best])
    exceed_max=int(np.count_nonzero(np.asarray(maxima)>=target-1e-12))
    correction=0 if exhaustive else 1
    return dict(block=blocks,independent_sign_groups=len(groups),draws=count,exact=exhaustive,
                observed_max=float(target),null_median=float(np.median(maxima)),null_q95=float(np.quantile(maxima,.95)),
                max_adjusted_tail=(exceed_max+correction)/(count+correction),
                fixed_best_unadjusted_tail=(exceed_fixed+correction)/(count+correction))


def audit(search_dir,out):
    search_dir,out=Path(search_dir),Path(out)
    paths=sorted(search_dir.glob("trial_[0-9][0-9][0-9].csv"))
    if not paths:
        raise ValueError("No finished WFV receipts")
    protocol=json.loads((search_dir/"protocol.json").read_text())
    evidence={}
    series={}
    for f in paths:
        data=pd.read_csv(f)
        if data.date.min()<"2025-12-01" or data.date.max()>="2026-03-01":
            raise ValueError("This stability check is confined to pre-March fold predictions")
        evidence[f.name]=_sha(f)
        num=int(f.stem.split("_")[-1])
        d=data[data.organizer].groupby(["margin","date"],sort=True)[["delta","known"]].sum()
        for m,part in d.groupby(level="margin"):
            score=part.delta/part.known.clip(lower=1)
            series[f"{num:03d}@{m:.2f}"]=score.droplevel("margin")
    frame=pd.DataFrame(series).sort_index()
    if frame.isna().any().any():
        raise ValueError("Candidate exposure calendars differ")
    frame.insert(0,"hard",0.)
    by_month=frame.groupby(frame.index.str[:7])
    if len(by_month)!=3:
        raise ValueError("Expected three complete development folds")
    table=[]
    for month, test in by_month:
        prior=frame[frame.index.str[:7]<month]
        if prior.empty:
            continue
        winner=prior.columns[np.argmax(score_columns(prior.to_numpy()))]
        realized=test[winner]
        table.append(dict(fit_through=prior.index.max(),test_month=month,fit_days=len(prior),test_days=len(test),
                          candidate=winner,calibration_score=score_columns(prior[[winner]].to_numpy())[0],
                          test_mean=float(realized.mean()),test_score=float(score_columns(realized.to_numpy()[:,None])[0]),
                          days_positive=int((realized>1e-12).sum()),days_negative=int((realized< -1e-12).sum())))
    matrix=frame.to_numpy()
    null=[simultaneous_max(matrix,frame.index,blocks=block) for block in ("day","week")]
    observed_scores=score_columns(matrix)
    order=np.argsort(-observed_scores,kind="stable")
    best=frame.columns[order[0]]
    result=dict(status="DIAGNOSTIC_COMPLETE",trials=len(paths),candidates_excluding_hard=len(series),
                unique_daily_effect_vectors=len(np.unique(np.round(matrix.T,7),axis=0)),
                days=len(frame),best=best,best_score=float(observed_scores[order[0]]),
                leave_forward=table,joint_sign_checks=null,protocol_sha256=_sha(search_dir/"protocol.json"),
                explanatory_limit="Equal-day conditional gate effect; six clock phases are separate accounts; block sign symmetry is a sensitivity assumption.",
                trial_hashes=evidence)
    out.mkdir(parents=True,exist_ok=False)
    frame.to_parquet(out/"development_candidate_days.parquet")
    pd.DataFrame(table).to_csv(out/"past_to_next_month.csv",index=False)
    (out/"stability.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("search",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=audit(args.search,args.out)
    print(json.dumps({k:v for k,v in result.items() if k!="trial_hashes"},indent=2))
