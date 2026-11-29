"""Different teachers for the same first-stop decision and the same economics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .build import HERE,sha256,write_json
from .stop_learn import PRICE,summary


def prepare(study):
    s=study/"stop_v1"
    x=pd.read_parquet(s/"states.parquet")
    e=pd.read_parquet(study/"entries.parquet",columns=["entry_id","target_level"])
    y=pd.read_parquet(s/"payoffs.parquet",filters=[("target_fraction","=",.5),("latency_ms","=",100),("guard","in",["hard","primary"])])
    h=y[y.guard=="hard"][["entry_id","net","mae"]].rename(columns={"net":"hard","mae":"hard_mae"})
    g=y[y.guard=="primary"][["entry_id","net","mae","reason","status"]].rename(columns={"net":"grace","mae":"grace_mae"})
    x=x.merge(e,on="entry_id",validate="1:1").merge(h,on="entry_id",validate="1:1").merge(g,on="entry_id",validate="1:1")
    x["delta"]=x.grace-x.hard;x["delta_R"]=x.delta/x.risk_unit
    x["left_R"]=x.side*(x.target_level-x.breach_px)/x.risk_unit
    x["recovered"]=(x.reason==3)&(x.status==1)
    x["extra_mae"]=x.grace_mae-x.hard_mae
    return x


def reg(x,y,w,test,params):
    if len(x)<60 or y.nunique()<2:return np.full(len(test),np.average(y,weights=w) if len(x) else 0.)
    return HistGradientBoostingRegressor(**params).fit(x,y,sample_weight=w).predict(test)


def prob(x,y,w,test,classes,params):
    observed=np.unique(y)
    result=np.zeros((len(test),len(classes)))
    if len(observed)==1:
        result[:,classes.index(observed[0])]=1.
    else:
        m=HistGradientBoostingClassifier(**params).fit(x,y,sample_weight=w)
        ps=m.predict_proba(test)
        for j,c in enumerate(m.classes_):result[:,classes.index(c)]=ps[:,j]
    return result


def fit_block(tr,te,cols,params):
    w=1/tr.groupby("origin_id").entry_id.transform("count");w*=len(w)/w.sum()
    x=tr[cols];xt=te[cols];y=tr.delta_R
    p=te[["entry_id","date","risk_unit"]].copy()
    p["unclipped_direct_R"]=reg(x,y,w,xt,params)
    label=np.select([y< -1e-8,y>1e-8],[-1,1],default=0)
    classes=prob(x,label,w,xt,[-1,0,1],params)
    loss=reg(x[label==-1],-y[label==-1],w[label==-1],xt,params)
    win=reg(x[label==1],y[label==1],w[label==1],xt,params)
    p["p_loss"],p["p_gain"]=classes[:,0],classes[:,2]
    p["win_probability_only"]=classes[:,2]-classes[:,0]
    p["three_outcome_value"]=classes[:,2]*np.maximum(win,0.)-classes[:,0]*np.maximum(loss,0.)
    rec=tr.recovered.astype(int)
    pr=prob(x,rec,w,xt,[0,1],params)[:,1]
    resid=reg(x[rec==1],(y-tr.left_R)[rec==1],w[rec==1],xt,params)
    other=reg(x[rec==0],y[rec==0],w[rec==0],xt,params)
    p["p_recovery"]=pr
    p["target_recovery_value"]=pr*(te.left_R.to_numpy()+resid)+(1-pr)*other
    return p


def fit_walk(data,dates,cfg):
    cols=list(PRICE)+["left_R"]+[k for k in data.columns if k.startswith(("book_","depth_top","flow_")) and k!="flow_available_ns"]
    preds=[]
    for split in ("selection","evaluation"):
        ds=[d for d in dates if ("2026-02-01"<=d<"2026-03-01" if split=="selection" else d>="2026-03-01")]
        for i in range(0,len(ds),5):
            group=ds[i:i+5];tr=data[(data.date<group[0])&data.delta.notna()];te=data[data.date.isin(group)]
            p=fit_block(tr,te,cols,cfg["model"]);p["fit_before"]=group[0];preds.append(p)
    return pd.concat(preds,ignore_index=True),cols


def decisions(df,cfg):
    arr={"hard":np.zeros(len(df),bool),"grace":np.ones(len(df),bool)}
    for name in cfg["models"]:
        for th in ([0.] if name=="win_probability_only" else cfg["thresholds_R"]):
            arr[f"{name}@{th:.2f}"]=df[name].to_numpy()>th
    return arr


def score(df,dates,cfg):
    d=df[df.canonical&df.delta.notna()].reset_index(drop=True)
    out=[]
    for name,act in decisions(d,cfg).items():
        daily=pd.Series(np.where(act,d.delta,0),index=d.date).groupby(level=0).sum().reindex(dates,fill_value=0.)
        add=np.where(act,d.extra_mae,0)
        chosen=np.where(act,d.grace,d.hard)
        out.append(dict(model=name,breaches=len(d),graces=int(act.sum()),incremental_mae=float(add.sum()),
                        conditional_net=float(chosen.sum()),mae90_delta=float(np.quantile(add,.9)),**summary(daily)))
    return pd.DataFrame(out)


def matched(df,act):
    ix=list(df.groupby(["date","side"]).indices.values());a=df.delta.to_numpy()
    rng=np.random.default_rng(204109);vals=[]
    for _ in range(200):
        random=act.copy()
        for sub in ix:random[sub]=rng.permutation(act[sub])
        vals.append(a[random].sum())
    return dict(real=float(a[act].sum()),median=float(np.median(vals)),q025=float(np.quantile(vals,.025)),
                q975=float(np.quantile(vals,.975)),not_worse_than=int((a[act].sum()>=np.asarray(vals)-1e-8).sum()))


def synthetic(data,cols,cfg):
    # Known world with planted dependence on an observable at the breach. Split the
    # latent signed state by a train-only threshold, preserving real source support.
    tr=data[data.date<"2026-02-01"].copy();te=data[(data.date>="2026-03-01")&data.canonical].copy()
    cutoff=float(tr.drift_5s.median())
    g,l=cfg["synthetic"]["gain_R"],cfg["synthetic"]["loss_R"]
    rows=[]
    for seed in cfg["synthetic"]["seeds"]:
        # Shared uniforms pair the noise draws across signal sizes, independent of X.
        rng=np.random.default_rng(seed)
        u_train=rng.random(len(tr));u_test=rng.random(len(te))
        for signal in cfg["synthetic"]["risk_signals_R"]:
            for f,u in ((tr,u_train),(te,u_test)):
                direction=np.where(f.drift_5s.fillna(cutoff)>=cutoff,1.,-1.)
                p=(l+signal*direction)/(l+g)
                f["recovered"]=u<p;f["left_R"]=g;f["delta_R"]=np.where(f.recovered,g,-l)
                f["delta"]=f.delta_R*f.risk_unit;f["truth_R"]=signal*direction
            pred=fit_block(tr,te,cols,cfg["model"])
            for name in cfg["models"]:
                act=pred[name].to_numpy()>0
                theoretical=float(np.mean(np.where(act,te.truth_R,0.)))
                rows.append(dict(seed=seed,signal_R=signal,model=name,action_rate=float(act.mean()),
                    theoretical_gain_R_per_breach=theoretical,oracle_R=float(np.maximum(te.truth_R,0).mean()),
                    realized_gain_R_per_breach=float(np.where(act,te.delta_R,0).mean())))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();cfg=json.loads((HERE/"stop_hurdle_protocol.json").read_text())
    dates=json.loads((a.study/"receipt.json").read_text())["dates"]
    x=prepare(a.study);a.out.mkdir(parents=True,exist_ok=False);write_json(a.out/"protocol.json",cfg)
    with threadpool_limits(limits=1):pred,cols=fit_walk(x,dates,cfg)
    d=x.merge(pred.drop(columns=["date","risk_unit"]),on="entry_id",validate="1:1")
    pred.to_parquet(a.out/"predictions.parquet",index=False)
    ds=[i for i in dates if "2026-02-01"<=i<"2026-03-01"];de=[i for i in dates if i>="2026-03-01"]
    s=score(d[d.date.isin(ds)],ds,cfg);ev=d[d.date.isin(de)]
    e=score(ev,de,cfg);s.to_csv(a.out/"selection.csv",index=False);e.to_csv(a.out/"evaluation.csv",index=False)
    chosen=s.loc[s.lcb_score.idxmax(),"model"]
    learned=s[~s.model.isin(["hard","grace"])].sort_values("lcb_score",ascending=False,kind="stable").iloc[0].model
    known=ev[ev.canonical&ev.delta.notna()].reset_index(drop=True)
    audits=[]
    for month,subset in known.groupby(known.date.str[:7]):
        for name,act in decisions(subset,cfg).items():
            audits.append(dict(month=month,model=name,n=len(subset),graces=act.sum(),
                               cash=subset.delta.to_numpy()[act].sum(),mae_increment=subset.extra_mae.to_numpy()[act].sum()))
    pd.DataFrame(audits).to_csv(a.out/"months.csv",index=False)
    recovery_table=known.groupby("recovered").agg(n=("entry_id","size"),delta=("delta","mean"),mean_risk=("risk_unit","mean"))
    recovery_table.to_csv(a.out/"recovery_magnitudes.csv")
    with threadpool_limits(limits=1):syn=synthetic(x,cols,cfg)
    syn.to_csv(a.out/"synthetic.csv",index=False)
    report=dict(status="COMPLETE",features=cols,code_sha256=sha256(Path(__file__)),
               source_receipt_sha256=sha256(a.study/"stop_v1/receipt.json"),choices={})
    for label,name in (("chosen",chosen),("learned",learned)):
        row=e[e.model==name].iloc[0];act=decisions(known,cfg)[name]
        report["choices"][label]=dict(model=name,metric=row.to_dict(),matched_random=matched(known,act))
    write_json(a.out/"report.json",report)


if __name__=="__main__":main()
