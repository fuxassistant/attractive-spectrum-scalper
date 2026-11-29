"""Pre-2023 walk-forward learning after a real M1 signal and before its next open."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .spot_learn import SLOT_FEATURES,UTC_FEATURES,daily,phase,sample_slots,summaries,timing
from .spot_signal import FEATURES,PLAN_COLS,SIGNAL_COLS

NUM=FEATURES+SIGNAL_COLS+PLAN_COLS
COLS=NUM+UTC_FEATURES+SLOT_FEATURES


def data(src,year):
    if year not in range(2012,2023):raise ValueError("Ancillary signal study ends 2022")
    path=src/str(year)
    while not (path/"complete.json").exists():time.sleep(10)
    x=pd.read_parquet(path/"states.parquet");y=pd.read_parquet(path/"outcomes.parquet");slots=pd.read_parquet(path/"slots.parquet")
    if not x[["minute","action"]].equals(y[["minute","action"]]) or x.duplicated(["minute","action"]).any():raise ValueError("State/outcome key mismatch")
    i=np.searchsorted(slots.minute.to_numpy(),x.minute)
    if not np.array_equal(slots.minute.to_numpy()[i],x.minute) or np.any(np.diff(i)<0):raise ValueError("Unknown slot")
    return slots,x,y,i


def matrix(x):
    d=x[NUM].to_numpy(dtype=np.float32,copy=True).clip(-30,30)
    d[:,NUM.index("width")]=np.log1p(x.width).clip(0,6)
    d[:,NUM.index("lookback")]=x.lookback.to_numpy()/48
    m,inv=np.unique(x.event_minute.to_numpy(np.int64),return_inverse=True)
    return np.column_stack([d,timing(m)[inv]])


def pack(src,out,year,cfg):
    dst=out/f"{year}.npz"
    if dst.exists():return
    slots,x,y,ii=data(src,year)
    bad=np.bincount(ii,weights=(y.status!=1),minlength=len(slots))>0
    take=sample_slots(slots.minute,cfg["fit_divisor"])[ii]&~bad[ii]
    z=x[take];ys=y[take];risk=np.maximum(.2,.25*z.width.to_numpy())
    gross=ys.gross.to_numpy();mae=ys.mae_close.to_numpy();gb=ys.giveback_close.to_numpy()
    T=np.column_stack([(gross/risk).clip(-10,10),(mae/risk).clip(0,10),(gross>.5)&(mae<=1.5*risk)&(gb<=2*risk)])
    w=1/np.bincount(ii[take],minlength=len(slots))[ii[take]]
    np.savez_compressed(dst,X=matrix(z),Y=T.astype("f4"),w=w.astype("f4"),action=z.action.to_numpy(),cash=gross-.5)


def pool(cache,years):
    by={k:[] for k in ("X","Y","w","action","cash")}
    for yr in years:
        with np.load(cache/f"{yr}.npz",allow_pickle=False) as z:
            for k in by:by[k].append(z[k])
    return {k:np.concatenate(v) for k,v in by.items()}


def fit_train(train,name,cfg):
    cols=list(range(len(COLS)))
    if name=="tree_no_signal":cols=[i for i in cols if COLS[i] not in SIGNAL_COLS]
    if name=="tree_no_clock":cols=list(range(len(NUM)))
    X=train["X"][:,cols];Y=train["Y"];w=train["w"]/train["w"].mean()
    mean=np.average(Y,axis=0,weights=w);sd=np.sqrt(np.average((Y-mean)**2,weights=w,axis=0)).clip(.1,None)
    scaled=None
    if name=="ridge_full":
        scaled=StandardScaler().fit(X,sample_weight=w);X=scaled.transform(X);model=Ridge(alpha=cfg["ridge"])
    else:model=ExtraTreesRegressor(**cfg["tree"])
    with threadpool_limits(limits=1):model.fit(X,(Y-mean)/sd,sample_weight=w)
    return model,cols,scaled,mean,sd


@njit(cache=True)
def select(n,i,a,threshold):
    best=np.full(n,-np.inf);idx=np.full(n,-1,np.int32)
    for j in range(len(i)):
        k=i[j]
        if a[j]>threshold and a[j]>best[k]:best[k]=a[j];idx[k]=j
    return idx


def base_actions(x,i,n,train):
    gi=x.action.to_numpy()//18;kind=x.action.to_numpy()%18//3;r=x.action.to_numpy()%3
    rank=np.argsort([2,3,0,1,4,5])[gi]*100+np.argsort([1,0,2,3,4,5])[kind]*3+r
    a=train["action"];v=train["cash"];w=train["w"]
    count=np.bincount(a,weights=w,minlength=108);s=np.bincount(a,weights=v*w,minlength=108)
    prior=(s+50*np.average(v,weights=w))/(count+50)
    return dict(WAIT=np.full(n,-1,np.int32),mechanical=select(n,i,-rank.astype(float),-np.inf),
                static_rank=select(n,i,prior[x.action.to_numpy()],-np.inf))


def decide(train,slots,x,ids,cfg):
    acts=base_actions(x,ids,len(slots),train);X=matrix(x);risk=np.maximum(.2,.25*x.width.to_numpy())
    for name in cfg["models"]:
        model,cols,scaled,mu,sd=fit_train(train,name,cfg)
        mat=X[:,cols]
        if scaled is not None:mat=scaled.transform(mat)
        with threadpool_limits(limits=1):p=model.predict(mat)*sd+mu
        gross=p[:,0]*risk-.5;harm=np.maximum(p[:,1],0)*risk
        acts[name+"/forced"]=select(len(slots),ids,gross,-np.inf)
        for k,lambda_ in cfg["modes"].items():
            for m in cfg["margins"]:acts[f"{name}/{k}@{m:.2f}"]=select(len(slots),ids,gross-lambda_*harm,m)
    return acts


def values(slots,x,y,picked,fee):
    active=(picked>=0);ix=np.maximum(picked,0)
    # All selected rows represent already observed triggers. Unknown next open/exit remains separately counted.
    def col(k):return y[k].to_numpy()[ix]
    known=active&(col("status")==1);bad=active&~known
    r=np.maximum(.2,.25*x.width.to_numpy()[ix]);net=col("gross")-fee;mae=col("mae_close");gb=col("giveback_close")
    begun=active&np.isfinite(col("fill_bar"));lo=col("standing_gross_lo")-fee;hi=col("standing_gross_hi")-fee
    st_known=begun&np.isfinite(lo)&np.isfinite(hi)
    return dict(slots=np.ones(len(picked)),valid_geometry=slots.prefix_geometries.to_numpy()>0,
         observed_signal=slots.gate.to_numpy()>0,no_trigger=slots.gate.to_numpy()==0,
         unknown_trigger=slots.gate.to_numpy()==-1,placed=active,fill=known,entered=begun,unknown=bad,
         cash=np.where(known,net,0),missing_at_minus1R=np.where(known,net,np.where(bad,-r,0)),
         mae=np.where(known,mae,0),strict=known&(net>=.5*r)&(mae<=.75*r)&(gb<=r),
         favorable=known&(net>0)&(mae<=1.5*r)&(gb<=2*r),
         standing_unknown=active&~st_known,standing_low=np.where(st_known,lo,0),standing_high=np.where(st_known,hi,0),
         standing_ambiguous=st_known&(hi-lo>1e-6),
         standing_favorable_lower=st_known&(lo>0)&(col("standing_mae_hi")<=1.5*r),
         standing_favorable_upper=st_known&(hi>0)&(col("standing_mae_lo")<=1.5*r))


def match(year,slots,x,y,ids,method,a,forced):
    n=len(slots);minute=slots.minute.to_numpy();ph=phase(minute)
    frame=pd.DataFrame(dict(day=minute//1440,phase=ph,hour=minute%1440//180,active=slots.gate>0))
    admit=a>=0;groups=[v for v in frame.groupby(["day","phase","hour","active"]).indices.values()
              if frame.active.iat[v[0]] and admit[v].any() and not admit[v].all()]
    start=np.searchsorted(ids,np.arange(n));end=np.searchsorted(ids,np.arange(n),side="right")
    real=values(slots,x,y,a,.5);rng=np.random.default_rng(7104+year);rows=[]
    for k in range(64):
        timing=admit.copy()
        for g in groups:timing[g]=rng.permutation(admit[g])
        random_row=start+(rng.random(n)*np.maximum(0,end-start)).astype(int)
        for label,b in (("action_same_gates",np.where(admit,random_row,-1)),
                       ("timing_same_count",np.where(timing,forced,-1)),
                       ("timing_and_action",np.where(timing,random_row,-1))):
            v=values(slots,x,y,b,.5);ok=~(v["unknown"]|real["unknown"])
            for p in (0,1):
                use=ok&(ph==p);rows.append(dict(year=year,method=method,phase=p,control=label,draw=k,
                      real=float(real["cash"][use].sum(dtype=np.float64)),control_cash=float(v["cash"][use].sum(dtype=np.float64)),
                      changed_gates=int(((a!=b)&use).sum()),actual_fills=int(real["fill"][use].sum()),control_fills=int(v["fill"][use].sum())))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();cfg=json.loads((a.source/"protocol.json").read_text())["cfg"]
    out=a.out;out.mkdir(parents=True,exist_ok=True);cache=out/"cache";cache.mkdir(exist_ok=True)
    identity=dict(cfg=cfg,code_sha256=sha256(Path(__file__)),source=sha256(a.source/"protocol.json"))
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=identity:raise ValueError("Changed signal rule")
    write_json(out/"protocol.json",identity)
    validation=range(2018,2023)
    for year in range(2013,2023):
        pack(a.source,cache,year,cfg)
        if year not in validation:continue
        dest=out/str(year);dest.mkdir(exist_ok=True)
        if (dest/"complete.json").exists():continue
        slots,x,y,ids=data(a.source,year);tr=pool(cache,range(year-5,year));acts=decide(tr,slots,x,ids,cfg);del tr
        df=pd.DataFrame(acts);df.insert(0,"minute",slots.minute);df.to_parquet(dest/"row_choices.parquet",index=False)
        ds=[]
        for name,act in acts.items():
            for cost in (.2,.5,.8):
                d=daily(slots.minute.to_numpy(),values(slots,x,y,act,cost));d["method"]=name;d["fee"]=cost;d["year"]=year;ds.append(d)
        pd.concat(ds,ignore_index=True).to_parquet(dest/"daily.parquet",index=False)
        write_json(dest/"complete.json",dict(train_years=list(range(year-5,year)),tested=year,
              source_sha256=sha256(a.source/str(year)/"complete.json"),choices_sha256=sha256(dest/"row_choices.parquet")))
        print("Post-signal forecast",year,flush=True)
    d=pd.concat([pd.read_parquet(out/str(yr)/"daily.parquet") for yr in validation],ignore_index=True)
    s=summaries(d);s.to_csv(out/"aggregate.csv",index=False)
    byyear=[]
    for yr,dd in d.groupby("year"):
        g=summaries(dd);g["year"]=yr;byyear.append(g)
    pd.concat(byyear,ignore_index=True).to_csv(out/"yearly.csv",index=False)
    yearly=d[d.fee==.5].groupby(["method","year"]).agg(fills=("fill","sum"),cash=("cash","sum"))
    fills=yearly.fills.unstack();yc=yearly.cash.unstack()
    pool_=s[(s.fee==.5)&(s.phase==-1)].set_index("method").copy()
    pool_["filled_both"]=fills.sum(1);pool_["min_year_fills"]=fills.min(1);pool_["positive_years"]=(yc>1e-6).sum(1)
    learned=pool_.index.to_series().str.contains("/")&~pool_.index.to_series().str.endswith("/forced")
    backed=(pool_.filled_both>=300)&(pool_.min_year_fills>=40)
    pool_["admitted"]=(learned&backed&(pool_.positive_years>=3))|(pool_.index=="WAIT")
    win=pool_[pool_.admitted].sort_values("lcb_score",ascending=False,kind="stable").index[0]
    comp=pool_[learned&backed].sort_values("lcb_score",ascending=False,kind="stable")
    active=comp.index[0] if len(comp) else "tree_full/forced"
    pool_.to_csv(out/"selection.csv");records=[]
    for yr in validation:
        slots,x,y,ids=data(a.source,yr);d0=pd.read_parquet(out/str(yr)/"row_choices.parquet")
        for name in set([win,active,"tree_full/forced"])-{"WAIT"}:
            force=name.split("/",1)[0]+"/forced"
            records.extend(match(yr,slots,x,y,ids,name,d0[name].to_numpy(),d0[force].to_numpy()))
    pd.DataFrame(records).to_csv(out/"matched.csv",index=False)
    write_json(out/"complete.json",dict(status="PRE_2023_POST_SIGNAL_DIAGNOSTIC",primary=win,active_comparator=active,
          years=list(validation),source_receipt=sha256(a.source/"complete.json"),code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
