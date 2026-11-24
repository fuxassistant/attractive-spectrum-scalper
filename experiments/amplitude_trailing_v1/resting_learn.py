"""Economic admission and action choice for orders at the wall, including unfilled/unknown slots."""
import argparse
from itertools import product
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from .profit_search import FOLDS
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

CONFIGS=list(product([24,65,140],["direct","hurdle","normalized"],[False,True]))
MARGINS=[0.,.08,.20]
ACTIONS=list(product([True,False],[0.,.15],[15,60,120],["active","rest"]))
BASIC=["width","spread","side","oriented_position","near","inset","ttl","standing","risk_unit","cost_ratio"]
PAST=["cycles","efficiency","outside","center_shift","width_change","clock_sin","clock_cos"]


def load(data,xy):
    all_files=sorted((data/"days").glob("*.parquet"))
    dates=sorted(json.loads((data/"complete.json").read_text()))
    if [f.stem for f in all_files]!=dates:raise ValueError("Incomplete resting days")
    cols=["date","origin_id","side","near","inset","ttl","width","spread","position","cycles","efficiency",
          "outside","center_shift","width_change","risk_unit"]
    ycols=["entry_status","entry_proof","exit_proof","active_net","active_mae","active_dd","rest_net","rest_mae","rest_dd"]
    f=pd.concat([pd.read_parquet(p,columns=cols+(ycols if xy else [])) for p in all_files],ignore_index=True)
    rows=[];lookup={v:i for i,v in enumerate(ACTIONS)}
    for e in ["active","rest"]:
        z=f[cols].copy();z["standing"]=int(e=="rest")
        z["action"]=[lookup[(a,b,c,e)] for a,b,c in zip(z.near,z.inset,z.ttl)]
        if xy:
            z[["net","mae","dd"]]=f[[e+"_net",e+"_mae",e+"_dd"]].to_numpy()
            z["entry_status"]=f.entry_status;z["entry_proof"]=f.entry_proof;z["exit_proof"]=f.exit_proof
        rows.append(z)
    d=pd.concat(rows,ignore_index=True).sort_values(["origin_id","action"]).reset_index(drop=True)
    if not np.array_equal(d.action.to_numpy().reshape(-1,len(ACTIONS)),np.broadcast_to(np.arange(len(ACTIONS)),(len(d)//len(ACTIONS),len(ACTIONS)))):
        raise ValueError("Action inventory differs")
    d["oriented_position"]=np.where(d.side.eq(1),d.position,1.-d.position)
    d["cost_ratio"]=(d.spread+.30)/d.width
    angle=d.origin_id%86400*(2*np.pi/86400)
    d["clock_sin"]=np.sin(angle);d["clock_cos"]=np.cos(angle)
    return d


def features(d,cfg):
    return d[BASIC+(PAST if cfg[2] else [])].fillna(-1000).to_numpy(dtype=np.float32)


def fit(d,cfg):
    leaf,target,_=cfg
    kw=dict(n_estimators=75,max_depth=9,min_samples_leaf=leaf,max_features=.85,random_state=773,n_jobs=2)
    x=features(d,cfg);y=d.net.to_numpy();valid=np.isfinite(y)
    weight=1/d.groupby("date").date.transform("size").to_numpy(float)
    if target=="hurdle":
        observed=d.entry_status.ne(2)
        filled=d.entry_status.eq(1)
        hurdle=ExtraTreesClassifier(**kw).fit(x[observed],filled[observed],sample_weight=weight[observed])
        valid&=filled.to_numpy()
    else:hurdle=None
    val=y if target=="direct" else y/d.risk_unit.to_numpy()
    reg=ExtraTreesRegressor(**kw).fit(x[valid],val[valid],sample_weight=weight[valid])
    reg.n_jobs=1
    if hurdle:hurdle.n_jobs=1
    return hurdle,reg


def predict(d,cfg,models):
    x=features(d,cfg);h,m=models
    val=m.predict(x)
    if cfg[1]!="direct":val*=d.risk_unit.to_numpy()
    if h:val*=h.predict_proba(x)[:,1]
    return np.round(val,7).reshape(-1,len(ACTIONS))


def choices(v,margin):
    a=v.argmax(1);a[v.max(1)<=margin]=-1
    return a


def ledger(f,ch):
    idx=np.arange(len(ch))*len(ACTIONS)+np.maximum(0,ch)
    result=f.iloc[idx][["date","origin_id","risk_unit","entry_status","entry_proof","exit_proof","net","mae","dd"]].copy()
    result["action"]=ch;idle=ch<0;result.loc[idle,["net","mae","dd"]]=0.;result.loc[idle,"entry_status"]=0
    result.loc[idle,["entry_proof","exit_proof"]]="wait"
    r=result.risk_unit
    result["strict"]=(result.net>=.5*r-1e-6)&(result.mae<=.75*r+1e-6)&(result.dd<=r+1e-6)
    result["favorable"]=(result.net>1e-6)&(result.mae<=1.5*r+1e-6)&(result.dd<=2*r+1e-6)
    return result


def daily(f):
    return f.assign(order=f.action.ge(0),filled=f.entry_status.eq(1),unknown=f.net.isna()).groupby("date",as_index=False).agg(
        eligible=("origin_id","size"),orders=("order","sum"),filled=("filled","sum"),unknown=("unknown","sum"),
        completed=("net","count"),net=("net","sum"),strict=("strict","sum"),favorable=("favorable","sum"))


def train_only(src,out):
    out.mkdir(parents=True,exist_ok=False);d=load(src,True)
    if d.date.max()>="2026-03-01":raise ValueError("Out-of-epoch data")
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),input=sha256(src/"complete.json"),configs=CONFIGS,
        folds=FOLDS,margins=MARGINS,rule="one chronological 12m portfolio: maximize mean known net/day minus one standard error. Apply only when positive with >=30 fills over the 3 forward months; also report unfiltered and always-submit winners."))
    report=[]
    for n,cfg in enumerate(CONFIGS):
        for lo,hi in FOLDS:
            tr=d[d.date<lo];v=d[(d.date>=lo)&(d.date<hi)]
            scores=predict(v,cfg,fit(tr,cfg))
            for margin in [-1e8]+MARGINS:
                r=daily(ledger(v,choices(scores,margin)))
                report.append(r.assign(trial=n,margin=margin))
    all_days=pd.concat(report,ignore_index=True);all_days.to_parquet(out/"forward_days.parquet",index=False)
    rankings=[]
    for (i,margin),g in all_days.groupby(["trial","margin"]):
        rankings.append(dict(trial=int(i),margin=margin,score=float(g.net.mean()-g.net.sem()),net=float(g.net.sum()),
                             fills=int(g.filled.sum()),orders=int(g.orders.sum()),unknown=int(g.unknown.sum())))
    rank=pd.DataFrame(rankings).sort_values(["score","trial","margin"],ascending=[False,True,False])
    rank.to_csv(out/"ranking.csv",index=False)
    eligible=rank[(rank.margin>=0)&(rank.fills>=30)]
    force=rank[rank.margin<0].iloc[0].to_dict()
    active=rank[(rank.margin>=0)&(rank.orders>0)]
    soft=active.iloc[0].to_dict() if len(active) else force
    best=eligible.iloc[0].to_dict() if len(eligible) else soft
    choices_={n:dict(trial=int(v["trial"]),margin=float(v["margin"])) for n,v in [("primary",best),("diagnostic",soft),("forced",force)]}
    fixed=int(d.groupby("action").net.mean().idxmax())
    cfg=dict(roles=choices_,enable=bool(len(eligible) and best["score"]>0),fixed=fixed,rank=sha256(out/"ranking.csv"),
             model={},actions=ACTIONS)
    for num in {v["trial"] for v in choices_.values()}:
        fn=out/f"model_{num}.joblib";joblib.dump(fit(d,CONFIGS[num]),fn,compress=2);cfg["model"][str(num)]=sha256(fn)
    write_json(out/"freeze.json",cfg)


def seal(src,out):
    if (out/"seal.json").exists():raise FileExistsError("Already sealed")
    cfg=json.loads((out/"freeze.json").read_text())
    d=load(src,False)
    if d.date.min()<"2026-03-01":raise ValueError("Wrong evaluation period")
    selected=d.iloc[::len(ACTIONS)][["date","origin_id"]].reset_index(drop=True)
    for role,spec in cfg["roles"].items():
        i=spec["trial"];fn=out/f"model_{i}.joblib"
        if sha256(fn)!=cfg["model"][str(i)]:raise ValueError("Model changed")
        selected[role]=choices(predict(d,CONFIGS[i],joblib.load(fn)),spec["margin"])
    if not cfg["enable"]:selected["primary"]=-1
    selected["fixed"]=cfg["fixed"];selected["wait"]=-1
    selected["near60_active"]=ACTIONS.index((True,0.,60,"active"))
    selected["near60_rest"]=ACTIONS.index((True,0.,60,"rest"))
    selected.to_parquet(out/"choices.parquet",index=False)
    write_json(out/"seal.json",dict(decisions=sha256(out/"choices.parquet"),freeze=sha256(out/"freeze.json"),
                                  projection=BASIC+PAST))


def score(src,out):
    if (out/"summary.csv").exists():raise FileExistsError("Already scored")
    seal_=json.loads((out/"seal.json").read_text())
    if sha256(out/"choices.parquet")!=seal_["decisions"]:raise ValueError("Choice seal changed")
    choices_=pd.read_parquet(out/"choices.parquet");d=load(src,True)
    if not np.array_equal(choices_.origin_id,d.iloc[::len(ACTIONS)].origin_id):raise ValueError("Mismatched chronology")
    roles={role:ledger(d,choices_[role].to_numpy()) for role in choices_.columns[2:]}
    reports=[];all_days=[]
    for name,f in roles.items():
        days=daily(f);all_days.append(days.assign(role=name))
        values=days.net.to_numpy()
        rng=np.random.default_rng(3306)
        ci=np.quantile(values[rng.integers(0,len(values),(10000,len(values)))].sum(1),[.025,.975])
        reports.append(dict(role=name,scheduled=101*len(days),**days.select_dtypes("number").sum().to_dict(),
                            net_low=ci[0],net_high=ci[1],q10_day=np.quantile(values,.1)))
    pd.DataFrame(reports).to_csv(out/"summary.csv",index=False)
    pd.concat(all_days,ignore_index=True).to_csv(out/"evaluation_days.csv",index=False)
    pd.concat([v.assign(role=k) for k,v in roles.items()]).to_parquet(out/"ledger.parquet",index=False)
    # Same-timing/different-action evidence on the same preplanned roster of eligible origins.
    rng=np.random.default_rng(661)
    a=choices_.forced.to_numpy();cash=d.net.to_numpy().reshape(-1,len(ACTIONS));ii=np.arange(len(a))
    groups=choices_.groupby(["date",choices_.origin_id//3600%24//3]).indices
    random=[]
    for k in range(500):
        ch=a.copy()
        for ix in groups.values():ch[ix]=rng.permutation(a[ix])
        payoff=cash[ii,ch]
        random.append((k,float(np.nansum(payoff)),int(np.isnan(payoff).sum())))
    pd.DataFrame(random,columns=["control","net","unknown"]).to_csv(out/"matched_random.csv",index=False)
    write_json(out/"receipt.json",dict(test=sha256(src/"complete.json"),seal=sha256(out/"seal.json"),summary=sha256(out/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["train","seal","score"]);p.add_argument("src",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();{"train":train_only,"seal":seal,"score":score}[a.mode](a.src,a.out)
