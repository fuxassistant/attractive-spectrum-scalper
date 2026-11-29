"""Expose only already-settled virtual trend and frozen-POI trades to the original GRU."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
from numba import njit

from .legacy import RESULT,SCRATCH
from .legacy_corrected import corrected_cache,fit_one
from .legacy_gc import upstream


@njit
def mature_outcomes(t,ft,close,fill,atr,phase,eligible,side,target,mode):
    # Each family holds at most one shadow position. Completed observations are
    # later joined strictly after their publication, including censored paths.
    records=np.zeros((len(t)//4+8,8))
    count=0
    i=0
    while i<len(t)-1:
        if t[i]%900000 or not eligible[i] or not side[i] or not np.isfinite(atr[i]) or atr[i]<=0:
            i+=1
            continue
        orientation=side[i]
        if mode==1 and (not np.isfinite(target[i]) or orientation*(target[i]-close[i])<=0):
            i+=1
            continue
        j=i+1
        observed=ft[i]==t[i]
        worst=0.
        while observed and j<len(t):
            if t[j]-t[j-1]!=180000:
                observed=False
                break
            change=orientation*(close[j]-fill[i])
            worst=max(worst,-change)
            leaving=(phase[j]!=phase[i]) or (phase[j]==0)
            if mode==0:
                leaving=leaving or side[j]!=orientation
            else:
                room=orientation*(target[i]-close[i])
                leaving=leaving or orientation*(close[j]-target[i])>=0 or change<=-room
            if leaving:
                observed=ft[j]==t[j]
                break
            j+=1
        if j>=len(t):
            break
        net=orientation*(fill[j]-fill[i])-.45 if observed else np.nan
        ready=max(t[j]+1,ft[j]+60000) if observed else max(t[j]+1,ft[i]+60000)
        if count>=len(records):
            raise ValueError("shadow output too small")
        records[count]=np.array([float(i),float(j),float(ready),float(orientation),
            net/atr[i] if observed else np.nan,(worst+.45)/atr[i] if observed else np.nan,
            (t[j]-t[i])/60000.,net])
        count+=1
        i=j+1
    return records[:count]


def create_inputs(data):
    names=data.manifest["feature_names"]
    ref=np.asarray(data.close)
    atr=np.asarray(data.atr)
    d1=np.asarray(data.X[:,names.index("poi_above_distance_atr")])
    d2=np.asarray(data.X[:,names.index("poi_below_distance_atr")])
    # Resolve a tie with WAIT. A single available side is a valid hypothesis.
    up=np.where(np.isfinite(d1),d1,np.inf)
    down=np.where(np.isfinite(d2),d2,np.inf)
    s=np.where(up<down,1,np.where(down<up,-1,0)).astype(np.int8)
    distance=np.where(s>0,up,down)
    offset=np.multiply(s,distance,out=np.full(len(atr),np.nan),where=s!=0)
    level=ref+offset*atr
    trend=np.asarray(data.mechanical_side)
    fields={"price_over_prior_atr":np.divide(ref,atr,out=np.full(len(ref),np.nan),where=atr>0),
            "current_bb_momentum_side":trend.astype(float),"current_nearest_poi_side":s.astype(float)}
    tokens={}
    ledger=[]
    for tag,side,goal,mode in (("trend",trend,np.zeros(len(s)),0),("level",s,level,1)):
        rec=mature_outcomes(data.time,data.fill_time,ref,data.fill,atr,data.phase,data.eligible,side,goal,mode)
        p=pd.DataFrame(rec,columns=["origin","exit","mature","side","payout_atr","adverse_atr","minutes","payout"])
        p=p.sort_values(["mature","exit"],kind="stable").reset_index(drop=True)
        p["mature"]=p.mature.astype(np.int64)
        p["origin"]=p.origin.astype(np.int64)
        p["exit"]=p.exit.astype(np.int64)
        p["start_ms"]=data.time[p.origin]
        p["end_ms"]=data.time[p.exit]
        p["family"]=tag
        ledger.append(p)
        assert (p.start_ms<p.end_ms).all() and (p.end_ms<p.mature).all()
        idx=p.mature.to_numpy().searchsorted(data.time,"left")-1
        pair=[]
        for lag,name in ((1,"previous"),(0,"last")):
            pos=idx-lag
            safe=np.maximum(pos,0)
            age=data.time-p.mature.to_numpy()[safe]
            use=(pos>=0)&(age>=1)&(age<=5*86400000)
            assert np.all(p.mature.to_numpy()[safe[use]]<data.time[use])
            layout=[]
            for col in ("side","payout_atr","adverse_atr","minutes"):
                feature=f"paper_{tag}_{name}_{col}"
                fields[feature]=np.where(use,p[col].to_numpy()[safe],np.nan).astype(np.float32)
                layout.append(feature)
            pair.append(layout)
        tokens["paper_"+tag]=pair
    pd.concat(ledger,ignore_index=True).to_parquet(RESULT/"mechanical_mature_history.parquet",index=False)
    return fields,tokens


def build_cache(mode,fields,tokens):
    base=SCRATCH/"correctday/cache"
    dest=SCRATCH/(mode+"/cache")
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"manifest.json").is_file():
        return dest
    old=np.load(base/"X.npy",mmap_mode="r")
    meta=json.loads((base/"manifest.json").read_text())
    selected=list(fields) if mode=="paperhistory" else list(fields)[:1 if mode=="paperratio" else 3]
    new=np.lib.format.open_memmap(dest/"X.partial","w+",dtype=np.float32,
                                  shape=(len(old),old.shape[1]+len(selected)))
    for i in range(0,len(old),32768):
        s=slice(i,i+32768)
        new[s,:old.shape[1]]=old[s]
        new[s,old.shape[1]:]=np.column_stack([fields[k][s] for k in selected])
    new.flush()
    del new
    (dest/"X.partial").replace(dest/"X.npy")
    for p in base.glob("*.npy"):
        if p.name!="X.npy" and not (dest/p.name).exists():
            os.link(p,dest/p.name)
    meta["groups"]["mechanical"]=[len(meta["feature_names"]),len(meta["feature_names"])+len(selected)]
    meta["feature_names"]+=selected
    meta["features"]=len(meta["feature_names"])
    if mode=="paperhistory":
        meta["ordered_visit_features"].update(tokens)
    meta["mechanical_input"]=dict(mode=mode,fee_per_fill=.225,clock="M3 past-only; both portfolios originate on UTC 15m slots",
        labels="trend switches/phase boundary; frozen nearest POI vs symmetric adverse move/phase boundary",
        availability="strictly after reported exit fill open plus one observed minute; five-calendar-day memory")
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2))
    (RESULT/(mode+"_manifest.json")).write_text(json.dumps(meta["mechanical_input"]|dict(
        features=selected,tokens=tokens if mode=="paperhistory" else {},
        source_col_sha256=hashlib.sha256(np.ascontiguousarray(fields[selected[0]])).hexdigest()),indent=2))
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    due=datetime.fromisoformat(parser.parse_args().until)
    data=upstream("correctday_seed31_oneway0.225") if (SCRATCH/"correctday/cache/manifest.json").exists() else None
    if data is None:
        upstream()
        corrected_cache()
        data=upstream("correctday_seed31_oneway0.225")
    features,groups=create_inputs(data)
    paths={mode:build_cache(mode,features,groups) for mode in ("paperhistory","paperstate")}
    for seed,mode in ((31,"paperhistory"),(31,"paperstate"),(73,"paperhistory"),(73,"paperstate")):
        if datetime.now(timezone.utc)<due:
            fit_one(paths[mode],seed,.225,prefix=mode)
