"""Does the actual stopped price carry incremental actionable information at the gate?"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .stop_delay_learn import PRICE as DELAY_PRICE
from .stop_learn import PRICE,summary


def datasets(study,raw):
    stop=study/"stop_v1";delayed=study/"stop_delay_v1"
    x0=pd.read_parquet(stop/"states.parquet")
    y0=pd.read_parquet(stop/"payoffs.parquet",filters=[("latency_ms","=",100),("target_fraction","=",.5),
                                                       ("guard","in",["hard","primary"])])
    yy=y0.pivot(index="entry_id",columns="guard",values="net")
    z=x0.merge(yy,on="entry_id",validate="1:1").rename(columns={"primary":"grace"})
    z["close"],z["active"],z["delay_s"]=z.hard,1,0
    x3=pd.read_parquet(delayed/"states.parquet",filters=[("delay_s","=",3)])
    y3=pd.read_parquet(delayed/"payoffs.parquet",filters=[("delay_s","=",3)])
    n=x3.merge(y3[["entry_id","hard","grace","close_100"]],on="entry_id",validate="1:1").rename(columns={"close_100":"close"})
    n=n.merge(x0[["entry_id","prior_nine_date","ny_local_second"]],on="entry_id",suffixes=("","_for_all"),validate="1:1")
    n["ny_local_second"]=n.ny_local_second_for_all
    datasets=[]
    for g in (z,n):
        gates=raw[raw.delay_s==g.delay_s.iat[0]].drop(columns=["date","origin_id","side","stop_level","gate_ns","delay_s"])
        tmp=g.merge(gates,on="entry_id",how="left",validate="1:1")
        if tmp.loc[tmp.active==1,"mirror_same_tick"].isna().any():raise ValueError("Missing active address state")
        tmp["label"]=tmp.close-tmp.grace
        datasets.append(tmp)
    return datasets


def families(df):
    base=PRICE if df.delay_s.iat[0]==0 else DELAY_PRICE
    base=list(base)
    global_cols=base+[col for col in df.columns if col.startswith(("book_","depth_top","flow_","init_book_",
                                "init_flow","change_pressure","change_flow")) and col!="flow_available_ns"]
    def address(name,windows=("5s","20s"),kind="all"):
        pfx=tuple(f"{name}_{w}_" for w in windows)
        return [v for v in df.columns if v.startswith(pfx) and (kind=="all" or v.endswith("_dwell") or
            (kind=="trade" and "_trade_" in v) or (kind=="orders" and "_trade_" not in v))]
    dwell=[c for c in address("stop") if c.endswith("_dwell")]
    return {"price":base,"global":global_cols,"dwell":global_cols+dwell,
            "stop_trades":global_cols+address("stop",kind="trade"),
            "stop_orders":global_cols+address("stop",kind="orders"),
            "stop_all":global_cols+address("stop"),"pre_stop":global_cols+address("pre_stop"),
            "stale":global_cols+address("stop",("prior",)),
            **{name:global_cols+address(name) for name in ("inner","outer","mirror")}}


def fit(data,roster,cfg):
    feat_sets=families(data)
    predictions=[]
    for split in ("selection","evaluation"):
        ds=[d for d in roster if ("2026-02-01"<=d<"2026-03-01" if split=="selection" else d>="2026-03-01")]
        for i in range(0,len(ds),5):
            days=ds[i:i+5];tr=data[(data.date<days[0])&(data.active==1)&data.label.notna()]
            te=data[data.date.isin(days)&(data.active==1)]
            w=1/tr.groupby("origin_id").entry_id.transform("count")
            p=te[["entry_id","date","delay_s"]].copy()
            for fam,cols in feat_sets.items():
                m=HistGradientBoostingRegressor(**cfg["model"]).fit(tr[cols],tr.label,sample_weight=w*len(w)/w.sum())
                p[fam]=m.predict(te[cols])
            p["fit_before"]=days[0];predictions.append(p)
    return pd.concat(predictions,ignore_index=True),feat_sets


def variants(data,names,cfg):
    active=data.active==1
    result={"hard":np.full(len(data),"hard",object),"grace":np.full(len(data),"grace",object)}
    if data.delay_s.iat[0]>0:result["close_when_active"]=np.where(active,"close","grace")
    for name in names:
        for th in cfg["margins_usd"]:
            result[f"{name}@{th:.2f}"]=np.where(active&(data[name]>th),"close","grace")
    return result


def metrics(data,dates,names,cfg,subsets=False):
    d=data.copy();d=d[d.canonical].reset_index(drop=True)
    masks={"all":np.ones(len(d),bool)}
    if subsets:
        masks.update(prior_nine=d.prior_nine_date.to_numpy(),other_dates=~d.prior_nine_date.to_numpy(),
             march=d.date.str.startswith("2026-03").to_numpy(),april=d.date.str.startswith("2026-04").to_numpy(),
             long=(d.side==1).to_numpy(),short=(d.side==-1).to_numpy(),
             ny_morning=d.ny_local_second.between(8*3600,12*3600-1).to_numpy(),
             ny_other=~d.ny_local_second.between(8*3600,12*3600-1).to_numpy())
    active=d.active==1
    known=d.hard.notna()&d.grace.notna()&(~active|d.close.notna())
    rows=[]
    for variant,act in variants(d,names,cfg).items():
        cash=np.select([act=="hard",act=="close"],[d.hard,d.close],default=d.grace)
        delta=cash-d.hard.to_numpy()
        for tag,mask in masks.items():
            ok=known&mask
            ds=dates
            if tag in ("prior_nine","other_dates","march","april"):
                ds=sorted(d.loc[mask,"date"].unique())
            if not ds:continue
            daily=pd.Series(delta[ok],index=d.date[ok]).groupby(level=0).sum().reindex(ds,fill_value=0)
            rows.append(dict(delay_s=int(d.delay_s.iat[0]),subset=tag,model=variant,
                    n=int(mask.sum()),known=int(ok.sum()),active=int((ok&active).sum()),
                    chose_close=int((ok&(act=="close")).sum()),**summary(daily)))
    return pd.DataFrame(rows)


def placebo(data,method,names,cfg):
    d=data[data.canonical].reset_index(drop=True)
    act=variants(d,names,cfg)[method]
    live=(d.active==1)&d.hard.notna()&d.close.notna()&d.grace.notna()
    if method=="hard":return {"status":"hard baseline"}
    d["choose_close"]=(act=="close")
    use=d[live].reset_index(drop=True)
    fixed=(d.grace-d.hard)[d.grace.notna()&d.hard.notna()&((d.active!=1)|d.close.notna())].sum()
    increment=(use.close-use.grace).to_numpy()
    truth=use.choose_close.to_numpy();groups=list(use.groupby(["date","side"]).indices.values())
    rng=np.random.default_rng(693)
    vals=[]
    for _ in range(200):
        control=truth.copy()
        for ix in groups:control[ix]=rng.permutation(truth[ix])
        vals.append(fixed+increment[control].sum())
    actual=fixed+increment[truth].sum()
    return dict(actual=float(actual),median=float(np.median(vals)),interval=[float(np.quantile(vals,q)) for q in (.025,.975)],
                not_worse_than=int(np.sum(actual>=np.asarray(vals)-1e-8)),draws=len(vals))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--score-computed-predictions",action="store_true")
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=a.score_computed_predictions)
    meta=json.loads((a.raw/"protocol.json").read_text());dates=meta["dates"];cfg=meta["config"]
    files=[a.raw/"days"/(d+".parquet") for d in dates]
    raw=pd.concat([pd.read_parquet(p,filters=[("delay_s","in",[0,3])]) for p in files],ignore_index=True)
    datasets_=datasets(a.study,raw)
    result={};select=[];evals=[];audits=[];joined=[];schema={}
    for src in datasets_:
        delay=int(src.delay_s.iat[0])
        if a.score_computed_predictions:
            preds=pd.read_parquet(a.out/f"predictions_{delay}s.parquet");sets=families(src)
            expected=src.loc[(src.active==1)&(src.date>="2026-02-01"),"entry_id"]
            if set(preds.entry_id)!=set(expected) or preds.entry_id.duplicated().any() or (preds.fit_before>preds.date).any():
                raise ValueError("Incomplete or misdated prediction cache")
        else:
            with threadpool_limits(limits=1):preds,sets=fit(src,dates,cfg)
        p=src.merge(preds.drop(columns=["date","delay_s"]),on="entry_id",how="left",validate="1:1")
        p["delay_s"]=delay;joined.append(p)
        if not a.score_computed_predictions:preds.to_parquet(a.out/f"predictions_{delay}s.parquet",index=False)
        schema[delay]=sets
        train=p[p.split=="selection"];ev=p[p.split=="evaluation"]
        ss=metrics(train,[d for d in dates if "2026-02-01"<=d<"2026-03-01"],sets,cfg)
        es=metrics(ev,[d for d in dates if d>="2026-03-01"],sets,cfg,subsets=True)
        select.append(ss);evals.append(es)
        # Interest is in decisions incremental to the global-book predictor. Compare all
        # frozen trial predictions on exactly the same active cases and canonical slots.
        ea=ev[ev.canonical&(ev.active==1)&ev.label.notna()]
        for name in sets:
            err=ea[name]-ea.label
            audits.append(dict(delay_s=delay,feature_set=name,n=len(err),mse=float((err*err).mean()),
                               mean_prediction=float(ea[name].mean()),mean_observed=float(ea.label.mean()),
                               corr=float(ea[name].corr(ea.label))))
    s=pd.concat(select,ignore_index=True);e=pd.concat(evals,ignore_index=True)
    s.to_csv(a.out/"selection.csv",index=False);e.to_csv(a.out/"evaluation_by_regime.csv",index=False)
    pd.DataFrame(audits).to_csv(a.out/"label_audit.csv",index=False)
    write_json(a.out/"features.json",schema)
    masks={"global_or_fixed":s.model.str.startswith(("price@","global@","dwell@"))|s.model.isin(["hard","grace","close_when_active"]),
           "true_stop":s.model.str.startswith(("stop_trades@","stop_orders@","stop_all@")),
           "decoy":s.model.str.startswith(("stale@","inner@","outer@","mirror@")),
           "all":pd.Series(True,index=s.index)}
    for name,mask in masks.items():
        b=s[mask].sort_values("lcb_score",ascending=False,kind="stable").iloc[0];delay=int(b.delay_s);key=b.model
        source=next(f for f in joined if f.delay_s.iat[0]==delay)
        row=e[(e.delay_s==delay)&(e.subset=="all")&(e.model==key)].iloc[0]
        result[name]=dict(method=key,delay_s=delay,selection=float(b.sum_delta),evaluation=row.to_dict(),
                          random=placebo(source[source.split=="evaluation"],key,schema[delay],cfg))
    live=joined[0].merge(pd.read_parquet(a.study/"entries.parquet",columns=["entry_id","stop_level"]),on="entry_id",validate="1:1")
    mid=live.breach_px+live.side*live.breach_spread*.5
    ticks=np.rint(10*(2*mid-live.stop_level))-np.rint(10*live.stop_level)
    write_json(a.out/"report.json",dict(status="COMPLETE",code_sha256=sha256(Path(__file__)),
              raw_receipt_sha256=sha256(a.raw/"receipt.json"),methods=result,
              used_completed_predictions=a.score_computed_predictions,
              fitted_source_sha256="b4193ca3a55b9910ccf2e282759630ee563dc0e7d8d77f145ed525e2bbfed0ce" if a.score_computed_predictions else sha256(Path(__file__)),
              mirror_at_same_tick=float(live.mirror_same_tick.mean()),
              mirror_bands_overlap=float((ticks.abs()<=2).mean())))


if __name__=="__main__":main()
