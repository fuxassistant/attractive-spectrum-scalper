"""Learn longevity and feasibility of a range game; score their transfer to a fixed real entry."""
import argparse
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from . import zone_life as life, corridor_state
from .profit_search import FOLDS
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

BASE=["scale","tilted","width","slope_half_w","position","relative_spread","abs_dist_mid"]
LIFE=[n for n in corridor_state.FEATURES if n not in BASE]
FEATURES={"geometry":BASE,"local_history":BASE+LIFE,"age":BASE+life.MEM,
          "full":BASE+LIFE+life.MEM,"false_history":BASE+LIFE+life.MEM}
TARGETS=["survive6m","survive12m","some_strict","some_favorable","fixed_favorable","fixed_profit"]


def label(f,name):
    if name.startswith("survive"):
        horizon=360 if name=="survive6m" else 720
        yes=f.remaining_observed_s.ge(horizon)
        return yes.to_numpy(),(yes|f.end_observed).to_numpy()
    if name.startswith("some"):
        typ=name[5:]
        yes=f[typ+"_yes"]; possible=f[typ+"_possible"]
        return yes.to_numpy(),(yes|~possible).to_numpy()
    y=f.reference_net.gt(0) if name=="fixed_profit" else f.reference_favorable
    return y.to_numpy(),f.reference_status.ne(2).to_numpy()


def X(f,rep,seed):
    x=f[FEATURES[rep]].to_numpy(dtype="float32",copy=True)
    if rep=="false_history":
        n=len(BASE);rng=np.random.default_rng(seed)
        b=(f.origin//(3600*life.NS)%24)//3
        for ix in f.groupby(["date","scale","tilted",b],sort=True).indices.values():
            if len(ix)>1:
                x[ix,n:]=x[np.roll(ix,int(rng.integers(1,len(ix)))),n:]
    return np.nan_to_num(x,nan=-1000.)


def trials():
    return list(itertools.product([(4,120),(6,220),(5,360)],TARGETS,FEATURES))


def summarize(df,pred,y,known):
    w=df[known]
    prob=pred[known];target=y[known]
    auc=roc_auc_score(target,prob) if len(np.unique(target))==2 else np.nan
    ap=average_precision_score(target,prob) if target.any() else np.nan
    return dict(n=len(df),known=len(w),positives=int(target.sum()),mean_pred=float(prob.mean()),
                auc=float(auc),ap=float(ap),base=float(target.mean()),brier=float(brier_score_loss(target,prob)))


def run(corpus,out,cutoff):
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(upstream=sha256(corpus/"receipt.json"),source=sha256(Path(__file__)),folds=FOLDS,
             trials=trials(),cutoff=cutoff,participation="training-prediction thresholds at 50/75/90/97th percentile, by scale and geometry; threshold frozen per forward fold",
             benchmark="same fixed near-wall reclaim plan regardless of existence of other successful alternatives")
    pp=out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=json.loads(json.dumps(cfg)):
        raise ValueError("Unmatched run")
    write_json(pp,cfg)
    f=pd.read_parquet(corpus/"zone_snapshots.parquet")
    if f.date.max()>="2026-03-01":raise ValueError("Evaluation rows in development")
    for trial,((depth,iters),target,rep) in enumerate(trials()):
        path=out/("trial_%03d.parquet"%trial)
        if path.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(cutoff):break
        started=time.perf_counter()
        y,known=label(f,target);x=X(f,rep,2234)
        quality=[];economic=[]
        for lo,hi in FOLDS:
            train=(f.date<lo).to_numpy()&known
            val=((f.date>=lo)&(f.date<hi)).to_numpy()
            # Model never sees final object length, future plan count or reference outcome.
            _,inv,counts=np.unique(f.loc[train,"date"],return_inverse=True,return_counts=True)
            weights=1/counts[inv]
            m=CatBoostClassifier(iterations=iters,depth=depth,learning_rate=.055,l2_leaf_reg=9,
                    allow_writing_files=False,verbose=False,thread_count=2,random_seed=947)
            if len(np.unique(y[train]))<2:
                pred=np.full(val.sum(),y[train].mean());ref=np.full(train.sum(),y[train].mean())
            else:
                m.fit(x[train],y[train],sample_weight=weights/weights.mean())
                pred=m.predict_proba(x[val],thread_count=1)[:,1]
                ref=m.predict_proba(x[train],thread_count=1)[:,1]
            vf=f.loc[val].copy().reset_index(drop=True);vf["p"]=pred
            fitdf=f.loc[train,["scale","tilted"]].copy();fitdf["p"]=ref
            for (sc,tilt),ix in vf.groupby(["scale","tilted"]).indices.items():
                sub=vf.iloc[ix]
                quality.append(dict(month=lo,scale=sc,tilted=tilt,**summarize(sub,pred[ix],y[val][ix],known[val][ix])))
                refp=fitdf[fitdf.scale.eq(sc)&fitdf.tilted.eq(tilt)].p
                for q in (0.,.50,.75,.90,.97):
                    threshold=-1 if q==0 else refp.quantile(q)
                    take=sub.p>threshold
                    d=pd.DataFrame(dict(date=sub.date,phase=sub.phase,attempt=take.astype(int),net=sub.reference_net.where(take,0),
                        unk=(take&sub.reference_status.eq(2)).astype(int),fill=(take&sub.reference_status.eq(1)).astype(int)))
                    stats=d.groupby(["date","phase"],as_index=False).sum(numeric_only=True)
                    economic.append(stats.assign(month=lo,scale=sc,tilted=tilt,q=q,threshold=threshold))
        pd.DataFrame(quality).to_csv(path.with_suffix(".csv"),index=False)
        tmp=path.with_suffix(".partial");pd.concat(economic,ignore_index=True).to_parquet(tmp,index=False);tmp.replace(path)
        print(trial,target,rep,round(time.perf_counter()-started,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("corpus",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--cutoff",default="2026-11-18T10:38:00Z");a=p.parse_args();run(a.corpus,a.out,a.cutoff)
