"""Cash and signed relative-value forecasts at completed Renko events."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .features import OUT
from .organizer import DEST
from .models import encode,forecasts,partition,TRAIN_END,DECAY

GEOM=["unit","history_rises","side","turn","early","nyhour","spread_now","batch","last_age","tempo","last8",
      "range15","vw_gap","vw_sig","vw_lon"]
FLOW=["book_now","book10","book60","book_change","log_depth","depth_change","updates5"]+[
    f"w{w}_{key}" for w in (15,60,300) for key in ("contracts","prints","net","range","efficiency","flips",
              "impact","activity","pace","spread_mean","spread_churn","gap_to_print","signed")]


def level(kind):
    return [kind+"_"+k for k in ("offset","dist","dwell","visits","dwell_now","approach")]


TIERS={"geometry":GEOM,"geometry_null":GEOM+level("null"),"geometry_dwell":GEOM+level("dwell"),
       "flow":GEOM+FLOW,"flow_null":GEOM+FLOW+level("null"),"flow_dwell":GEOM+FLOW+level("dwell"),
       "full":GEOM+FLOW+level("dwell")+level("volume")+["vol_share","dwell_share"]}


def read():
    f=pd.concat([pd.read_parquet(p) for p in sorted(DEST.glob("*.parquet"))],ignore_index=True)
    f=f.sort_values(["date","decision_ns"]).reset_index(drop=True)
    assert f.uid.is_unique and (f.bid<f.ask).all()
    assert (f.y_deadline>f.decision_ns).all() and (f.maturity>f.y_deadline).all()
    return f


def targets(f):
    ys={}
    for arm in ("fixed","runner"):
        for side in ("with","against"):
            ys[side+"_"+arm]=f[f"y_{side}_{arm}_100_cash"].clip(-25,25)
    s=f.y_with_fixed_100_status
    ys["favourable"]=s.eq(1).astype(float).where(s>=0)
    ys["adverse"]=s.eq(2).astype(float).where(s>=0)
    return ys


def ridge(f):
    ys=targets(f)
    predictions={}
    for tier,cols in TIERS.items():
        x=encode(f,cols)
        for tag,y in ys.items():
            p=forecasts(x,f,y.to_numpy())
            for i,fit in enumerate(("frozen","day","week")):
                predictions[f"{tier}_{tag}_{fit}"]=p[:,i]
    return pd.DataFrame(predictions)


def nonlinear(f,raw_loss=False):
    from catboost import CatBoostRegressor
    # Missing target on one alternative excludes the episode only from this joint fit.
    y=pd.DataFrame(targets(f)).to_numpy()
    valid=np.isfinite(y).all(axis=1)
    dates=f.date.to_numpy()
    uni,dayid=np.unique(dates,return_inverse=True)
    weeks=pd.to_datetime(f.date).dt.to_period("W").astype(str).to_numpy()
    test=dates>=TRAIN_END
    tags=list(targets(f))
    output={}
    for tier in (("full",) if raw_loss else ("geometry","flow_null","full")):
        x=f[TIERS[tier]].replace([np.inf,-np.inf],np.nan).to_numpy()
        for fit in ("frozen","week"):
            p=np.full(y.shape,np.nan)
            groups=[test] if fit=="frozen" else [(weeks==w)&test for w in np.unique(weeks[test])]
            for gi,g in enumerate(groups):
                first=dates[np.flatnonzero(g)[0]]
                train=(dates<first)&valid
                weight=(DECAY**(dayid[g][0]-1-dayid[train])) if fit=="week" else None
                model=CatBoostRegressor(loss_function="MultiRMSE",iterations=90,depth=4,learning_rate=.045,
                                    l2_leaf_reg=12,random_seed=2907,thread_count=1,verbose=False,allow_writing_files=False)
                mu=np.zeros(y.shape[1]) if raw_loss else np.mean(y[train],axis=0)
                sigma=np.ones(y.shape[1]) if raw_loss else np.maximum(np.std(y[train],axis=0),1e-6)
                model.fit(x[train],(y[train]-mu)/sigma,sample_weight=weight)
                p[g]=model.predict(x[g])*sigma+mu
            for i,tag in enumerate(tags):
                prefix="rawtree" if raw_loss else "tree"
                output[f"{prefix}{tier}_{tag}_{fit}"]=p[:,i]
            print("tree",tier,fit,flush=True)
    return pd.DataFrame(output)


def run(trees,raw_loss=False):
    f=read()
    assert f.date.min()<TRAIN_END and f.date.max()>="2026-09-25"
    print("rows",len(f),"days",f.date.nunique(),flush=True)
    p=nonlinear(f,raw_loss) if trees or raw_loss else ridge(f)
    p.insert(0,"uid",f.uid)
    filename="event_raw_trees.parquet" if raw_loss else ("event_trees.parquet" if trees else "event_ridge.parquet")
    p[f.date>=TRAIN_END].to_parquet(OUT/filename,index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trees",action="store_true")
    p.add_argument("--raw-loss",action="store_true")
    args=p.parse_args()
    with threadpool_limits(1):
        run(args.trees,args.raw_loss)
