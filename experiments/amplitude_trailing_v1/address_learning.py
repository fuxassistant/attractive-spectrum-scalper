"""Does the history at the actual order price improve prospective stop selection?

Counterfactual direction and target are fixed. Development folds are blocked by
date; time-rotations are robustness controls, not exchangeable randomized trials.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from . import profit_search as ps
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

KEY=["origin_ns","scale_s","side","target_frac","gate_ns"]
TYPES=["aggr","printed","shown","add","reduced","modify","passive","unknown"]
SETS=["base","at_mark","true_place","mirror","stale","full","rotated"]


def data(study,addresses,eval_days=False,include_outcomes=True):
    paths=[p for p in sorted((addresses/"days").glob("*.parquet")) if (p.stem>="2026-03-01")==eval_days]
    expected=[d for d in json.loads((addresses/"protocol.json").read_text())["dates"] if (d>="2026-03-01")==eval_days]
    if [p.stem for p in paths]!=expected:
        raise ValueError("Source calendar is incomplete")
    basecols=list(dict.fromkeys(KEY+ps.GEOM+ps.LIVE+ps.PATH+ps.BOOK+["risk","date"]))
    if include_outcomes:
        basecols += [f"{m}_{a}" for m in ("net","dd","mae") for a in ps.ARMS]
    blocks=[]
    for p in paths:
        s=pd.read_parquet(study/"days"/p.name,columns=basecols)
        state=s[s.gate_ns.ge(0)].copy()
        raw=pd.read_parquet(p)
        new={}
        side=raw.side.to_numpy()
        for loc,win in [("mark","20s"),("trigger","20s"),("stop","20s"),("mirror","20s"),("trigger","prior")]:
            idi=loc+"_"+win+"_"
            def val(k):
                return raw[idi+k].to_numpy(dtype="float32")
            def imbalance(x,y):
                return side*(x-y)/(x+y+1)
            buy,sell,bida,aska,bidc,askc=map(val,["buy_T","sell_T","bid_A","ask_A","bid_C","ask_C"])
            bf,af=val("bid_F"),val("ask_F")
            values=[imbalance(buy,sell),np.log1p(buy+sell),np.log1p(bida+aska),imbalance(bida,aska),
                    imbalance(bidc,askc),np.log1p(val("M_count")),imbalance(bf,af),
                    val("unknown_T")/(1+buy+sell+val("unknown_T"))]
            new.update({idi+n:v for n,v in zip(TYPES,values)})
        one=state.merge(pd.concat([raw[KEY],pd.DataFrame(new)],axis=1),on=KEY,how="left",validate="one_to_one")
        if len(one)!=len(raw):
            raise ValueError("Raw address states differ from gate states")
        blocks.append(one)
    f=pd.concat(blocks,ignore_index=True)
    f["organizer"]=f.relative_position.le(.5)&~(f.relative_position.eq(.5)&f.side.eq(-1))&f.scale_s.eq(360)&f.target_frac.eq(.85)
    f["phase"]=((f.origin_ns//10**9-(8*3600+15*60))//120)%6
    f["hourbin"]=(f.gate_ns//NS_HOUR)%24//3
    return f


NS_HOUR=3_600_000_000_000


def addr_columns(name):
    prefixes={"base":[],"at_mark":["mark_20s"],"true_place":["trigger_20s","stop_20s"],
              "mirror":["mirror_20s"],"stale":["trigger_prior"],
              "full":["mark_20s","trigger_20s","stop_20s"],"rotated":["mark_20s","trigger_20s","stop_20s"]}[name]
    return [p+"_"+t for p in prefixes for t in TYPES]


def matrix(f,name,seed):
    x=f[ps.FEATURES["full"]].fillna(-1000).to_numpy(np.float32)
    add=addr_columns(name)
    if not add:
        return x
    addr=f[add].fillna(-1000).to_numpy(np.float32)
    if name=="rotated":
        # The same deterministic donor rule applies within every day independently.
        # This negative control is intentionally unavailable to a deployable policy.
        rng=np.random.default_rng(seed)
        groups=f.groupby(["date","side","scale_s","target_frac","hourbin"]).indices
        delayed=addr.copy()
        for _,idx in groups.items():
            ids=idx[np.argsort(f.gate_ns.to_numpy()[idx],kind="stable")]
            if len(ids)>1:
                shift=rng.integers(max(1,len(ids)//4),max(2,3*len(ids)//4+1))
                delayed[ids]=addr[np.roll(ids,int(shift))]
        addr=delayed
    return np.column_stack((x,addr))


def train_predict(train,work,name,seed,depth,normal,model_path=None):
    x=matrix(train,name,seed)
    xf=matrix(work,name,seed)
    net,dd,_=ps.arrays(train)
    good=np.isfinite(net).all(1)&np.isfinite(dd).all(1)
    delta=net[:,1:]-net[:,:1]
    target=np.column_stack([delta,dd[:,:1]-dd[:,1:]])
    risk=train.risk.to_numpy()[:,None]
    if normal:
        target=target/risk
    model=CatBoostRegressor(iterations=150 if depth==4 else 225,depth=depth,
            loss_function="MultiRMSE",learning_rate=.055,l2_leaf_reg=10,verbose=False,
            allow_writing_files=False,thread_count=2,random_seed=404)
    weight=1/train.loc[good].groupby("date").date.transform("size").to_numpy(float)
    with threadpool_limits(2):
        model.fit(x[good],target[good],sample_weight=weight/weight.mean())
        pred=model.predict(xf)
    if normal:
        pred*=work.risk.to_numpy()[:,None]
    if model_path:
        model.save_model(str(model_path))
    return pred


def policies(pred):
    n=len(ps.ARMS)-1
    for tradeoff,margin in [(0.,.04),(0.,.12),(.20,.10)]:
        score=np.column_stack([np.zeros(len(pred)),np.round(pred[:,:n]+tradeoff*pred[:,n:],7)])
        yield tradeoff,margin,ps.selected(score,margin)


def worklist():
    fixed=[(name,0,depth,norm) for depth,norm in [(4,True),(4,False),(6,True),(6,False)]
           for name in SETS if name!="rotated"]
    # The same four-model selection budget is used for each rotated-address control.
    nulls=[("rotated",1200+seed,d,n) for seed in range(40)
           for d,n in [(4,True),(4,False),(6,True),(6,False)]]
    return fixed+nulls


def search(study,addresses,out,stop_utc):
    out.mkdir(parents=True,exist_ok=True)
    f=data(study,addresses)
    pp={"code":sha256(Path(__file__)),"address_source":sha256(addresses/"protocol.json"),
        "folds":ps.FOLDS,"trials":worklist(),"stop":stop_utc}
    ident=out/"protocol.json"
    if ident.exists() and json.loads(ident.read_text())!=json.loads(json.dumps(pp)):
        raise ValueError("Changed conditions for the address experiment")
    write_json(ident,pp)
    for trial,(name,seed,depth,norm) in enumerate(worklist()):
        dest=out/f"trial_{trial:03d}.parquet"
        if dest.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(stop_utc):break
        timer=time.perf_counter()
        rows=[]
        for start,end in ps.FOLDS:
            train=f[f.date<start];work=f[(f.date>=start)&(f.date<end)]
            pred=train_predict(train,work,name,seed,depth,norm)
            for weight,margin,choice in policies(pred):
                rows.append(ps.daily(work,choice).assign(name=name,seed=seed,depth=depth,norm=norm,
                                                        tradeoff=weight,margin=margin))
        tmp=dest.with_suffix(".partial")
        pd.concat(rows,ignore_index=True).to_parquet(tmp,index=False)
        tmp.replace(dest)
        print(trial,name,seed,round(time.perf_counter()-timer,2),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path);p.add_argument("addresses",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--stop-utc",default="2026-11-18T10:36:00Z")
    args=p.parse_args()
    search(args.study,args.addresses,args.out,args.stop_utc)
