"""Matched physical and native policy outcomes at archived real and control ranges."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .evaluate import ledger
from .event_eval import expand,hash_coin
from .models import partition,encode,forecasts,TRAIN_END
from .organizer import DEST
from .features import OUT
from .session_edges import EDGES
from .attribution import interval


def read():
    parts=[pd.read_parquet(p) for p in sorted(EDGES.glob("*.parquet"))]
    f=pd.concat([p for p in parts if len(p)],ignore_index=True)
    f=f.sort_values(["decision_ns","kind","outward"]).reset_index(drop=True)
    f["split"]=f.date.map(partition)
    f["first_out"]=(f["first"]==1).astype(float).where(f["first"].isin([-1,1]))
    f["out_first_any"]=(f["first"]==1).astype(float).where(f["first"].notna())
    f["half"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    f["repeat"]=(f.trial>=2).astype(int)
    f["out_back"]=(f.incoming>0).astype(int)
    f["ln_age"]=np.log1p(f.age);f["ln_trial"]=np.log1p(f.trial)
    f["is_london"]=f.phase.eq("London").astype(int)
    f["is_overlap"]=f.phase.eq("Overlap").astype(int)
    return f


def groups(f):
    return {"all":np.ones(len(f),bool),"first":f.trial==1,"repeat":f.trial>=2,
            "inside_approach":f.incoming<0,"outside_approach":f.incoming>0,
            "initial":f.initial==1,"never_accepted":f.accepted==0,"accepted":f.accepted==1}


def physical(f):
    out=[]
    for (split,kind),g in f.groupby(["split","kind"]):
        for state,mask in groups(g).items():
            for phase in ("all","London","Overlap","NY"):
                part=g[mask] if phase=="all" else g[mask&(g.phase==phase)]
                if part.empty:continue
                out.append(dict(split=split,kind=kind,state=state,phase=phase,n=len(part),dates=part.date.nunique(),
                           decisive=part.first_out.count(),outside_first=part.first_out.mean(),
                           no_barrier=(part["first"]==0).sum(),unknown=part["first"].isna().sum(),
                           ever_out=part.out_seen.mean(),ever_in=part.in_seen.mean(),
                           accepted_future=part.accepted_future.mean(),push=part.push.mean(),fade=part.fade.mean(),
                           push_quarter=part.push.quantile(.25),fade_quarter=part.fade.quantile(.25),
                           offset=part.z.mean(),spread_unknown=part.push.isna().sum()))
    pd.DataFrame(out).to_csv(OUT/"edge_physical.csv",index=False)


def balanced(g,keys,response):
    pairs=g.groupby([*keys,"kind"])[response].agg(["count","mean"]).unstack("kind").dropna()
    if not len(pairs) or not {"edge","interior"}.issubset(pairs["mean"].columns):
        return (0.,np.nan,np.nan,np.nan)
    w=pairs["count"].min(axis=1)
    real=np.average(pairs["mean"]["edge"],weights=w)
    interior=np.average(pairs["mean"]["interior"],weights=w)
    return w.sum(),real,interior,real-interior


def matched(f):
    f=f.copy()
    f["bin_z"]=np.searchsorted([-.25,.25],f.z)
    f["bin_unit"]=(f.unit>=f.loc[f.split=="train","unit"].median()).astype(int)
    keys=["phase","incoming","align","bin_z","bin_unit"]
    rows=[];weekrows=[]
    for split,g in f.groupby("split"):
        for name,m in groups(g).items():
            part=g[m]
            for response in ("first_out","push","fade","accepted_future"):
                n,pa,pb,d=balanced(part,keys,response)
                deltas=[]
                for wk,block in part.groupby("half"):
                    count,_,_,delta=balanced(block,keys,response)
                    if count>=4:
                        deltas.append(delta)
                        weekrows.append(dict(split=split,state=name,response=response,week=wk,n=count,difference=delta))
                lo,hi,lmin,lmax=interval(deltas)
                rows.append(dict(split=split,state=name,response=response,weight=n,edge=pa,interior=pb,
                                 difference=d,n_weeks=len(deltas),week_mean=np.mean(deltas) if deltas else np.nan,
                                 lo=lo,hi=hi,loo_low=lmin,loo_high=lmax))
    pd.DataFrame(rows).to_csv(OUT/"edge_controls.csv",index=False)
    pd.DataFrame(weekrows).to_csv(OUT/"edge_controls_weeks.csv",index=False)


def players(f,kind):
    offers=f[f.kind==kind].copy().reset_index(drop=True)
    test=(offers.date>=TRAIN_END).to_numpy();g=offers[test].copy().reset_index(drop=True)
    days=[p.stem for p in sorted(DEST.glob("*.parquet")) if p.stem>=TRAIN_END]
    mode={}
    for tag,cols in (("geometry",["unit","align","z","width","remaining","outward","is_london","is_overlap"]),
                     ("memory",["unit","align","z","width","remaining","outward","is_london","is_overlap",
                                "ln_age","ln_trial","repeat","incoming","accepted","initial"])):
        x=encode(offers,cols)
        estimates=[forecasts(x,offers,offers[key].clip(-20,20).to_numpy())[test] for key in ("push","fade")]
        for i,fit in enumerate(("frozen","day","week")):
            a,b=estimates[0][:,i],estimates[1][:,i]
            mode[tag,fit]=a>=b,np.maximum(a,b)
    allrows=[];weekly=[]
    coin=hash_coin(g.decision_ns.to_numpy());first=g.trial.to_numpy()==1;held=g.accepted.to_numpy()==0
    defs={"push":(np.ones(len(g),bool),np.ones(len(g))),"fade":(np.zeros(len(g),bool),np.ones(len(g))),
          "coin":(coin,np.ones(len(g))),"first_fade":(~first,first),"accepted_push":(~held,~held),
          "accepted_push_else_fade":(~held,np.ones(len(g)))}
    for (name,fit),(side,rank) in mode.items():
        defs[name+"_"+fit]=side,rank
        if name=="memory" and fit=="day":
            for desc,sel in (("mirror",~side),("coin",coin)):
                defs[name+"_"+fit+"_"+desc]=sel,rank
    for tag,(side,score) in defs.items():
        table=g[["uid","decision_ns","date"]].copy()
        table["cash"]=np.where(side,g.push,g.fade)
        table.loc[g.push.isna()|g.fade.isna(),"cash"]=np.nan
        # All signs compete for the same clock until the episode ends.
        table["end"]=np.maximum(g.deadline,g.decision_ns+100_000_000)+100_000_000
        dd,tr=ledger(table,np.asarray(score,dtype=float),"cash","end",days)
        dd["split"]=dd.date.map(partition);tr["split"]=tr.date.map(partition)
        rr,ww=expand(dd,tr,dict(model=tag,fit="edge",arm=kind,lat=100,control="equal_clock"))
        allrows.extend(rr);weekly.extend(ww)
    return allrows,weekly


def run():
    f=read();physical(f);matched(f)
    a=[];weeks=[]
    for kind in ("edge","interior"):
        rr,ww=players(f,kind);a.extend(rr);weeks.extend(ww)
    pd.DataFrame(a).to_csv(OUT/"edge_accounts.csv",index=False)
    pd.concat(weeks).to_csv(OUT/"edge_weeks.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):run()
