"""Counterfactual WAIT/continuation accounts after observed shadow losses at 4-out/2-back."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .dataset import OUT,RES
from .evaluate import select_account,summarize
from .paths_model import streams
from .train import Normalizer,geometry,mature_window


def add_choice(g,choice,cap):
    v=g[choice!=0].copy()
    away=choice[choice!=0]<0
    v["away"]=away
    v["pnlX"]=np.where(away,v["away_pnl"+str(cap)],v["pnl"+str(cap)])
    v["endX"]=np.where(away,v["away_end"+str(cap)],v["end"+str(cap)]).astype("int64")
    return v


def trade_row(g,choice,cap,dates):
    v=add_choice(g,choice,cap)
    stat,_,w=summarize(v,dates,"X")
    ledger,_=select_account(v,dates,"X")
    stat["away_proposed"]=v.away.sum()
    stat["away_orders"]=ledger.id.isin(v.loc[v.away,"id"]).sum()
    return stat,w


def regimes(f):
    bad=f.today_fade_n.ge(2)&f.today_fade_mean.lt(0)
    prev=f.prev_fade_n.ge(2)&f.prev_fade_mean.lt(0)
    pair=f.today_paired_n.ge(2)&f.today_adv_mean.gt(0)
    return dict(today_bad=bad.to_numpy(),both_days_bad=(bad&prev).to_numpy(),away_previously_better=pair.to_numpy())


def described(g):
    s=g[g.physical_first.ne("unknown")]
    return dict(n=len(g),first_known=len(s),toward_first=s.physical_first.eq("toward").sum(),away_first=s.physical_first.eq("away").sum(),
                neither=s.physical_first.eq("neither").sum(),tie=s.physical_first.eq("tie").sum(),toward_hit=g.kind_inf.eq(1).sum(),
                away_hit=g.away_kind_inf.eq(1).sum(),both_hit=(g.kind_inf.eq(1)&g.away_kind_inf.eq(1)).sum(),
                known_toward=g.kind_inf.ge(0).sum(),known_away=g.away_kind_inf.ge(0).sum(),
                paired4=(g.away_pnl4-g.pnl4).count(),adv4=(g.away_pnl4-g.pnl4).mean(),
                paired8=(g.away_pnl8-g.pnl8).count(),adv8=(g.away_pnl8-g.pnl8).mean())


def mechanics(f,calendar,pred,cut):
    g0=f[f.split.ne("train")].merge(pred[["id","returned"]],on="id",validate="one_to_one")
    accounts=[];segments=[];weeks=[]
    for split,g in g0.groupby("split"):
        dates=calendar[calendar.split.eq(split)].day
        state=regimes(g)
        low=g.returned.lt(cut["returned_q25"]).to_numpy(); high=g.returned.ge(cut["returned_q75"]).to_numpy()
        state.update(low_frozen_gru=low,high_frozen_gru=high)
        controls=dict(wait=np.zeros(len(g),int),always_toward=np.ones(len(g),int),always_away=-np.ones(len(g),int),
                      high_low_with_middle_wait=np.where(high,1,np.where(low,-1,0)))
        segments.append(dict(split=split,cell="all",**described(g)))
        for label,mask in state.items():
            segments.append(dict(split=split,cell=label,**described(g[mask])))
            controls[label+"_only_toward"]=mask.astype(int)
            controls[label+"_only_away"]=-mask.astype(int)
            controls[label+"_skip_else_toward"]=(~mask).astype(int)
            controls[label+"_flip_else_toward"]=np.where(mask,-1,1)
        for name,action in controls.items():
            for cap in [4,8]:
                st,w=trade_row(g,action,cap,dates)
                key=dict(split=split,rule=name,cap=cap)
                accounts.append(dict(**key,**st));weeks.append(w.rename_axis("week").reset_index().assign(**key))
    pd.DataFrame(segments).to_csv(OUT/"mirror_segments.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"mirror_mechanical_accounts.csv",index=False)
    pd.concat(weeks,ignore_index=True).to_csv(OUT/"mirror_mechanical_weekly.csv",index=False)


def matrix(f,tag,paths):
    index=paths.set_index("id").index.get_indexer(f.id)
    assert (index>=0).all()
    z=[geometry(f)]
    if tag in ["snapshot","feedback"]:
        z.append(streams(paths)["snap"][index])
    if tag=="feedback":
        cols=[d+"_"+c for d in ["today","prev"] for c in ["fade_n","fade_mean","paired_n","adv_mean","last_fade"]]
        context=f[cols].copy()
        for name in cols:
            if name.endswith("_n"):context[name]=np.log1p(context[name])
        z.append(context.to_numpy())
    raw=np.column_stack(z).astype("float32")
    norm=Normalizer(raw,np.flatnonzero(f.split.eq("train")))
    return norm.transform(raw)


def estimate_cash(x,y,tr,alpha,base=None):
    out=[]
    for j in range(y.shape[1]):
        valid=tr[np.isfinite(y[tr,j])]
        residual=y[valid,j] if base is None else y[valid,j]-base[valid,j]
        ridge=Ridge(alpha=alpha)
        ridge.fit(x[valid],residual)
        out.append(ridge.predict(x))
    return np.column_stack(out)


def learned(f,calendar):
    paths=pd.read_parquet(OUT/"paths.parquet")
    tr=np.flatnonzero(f.split.eq("train"))
    future=f[~f.split.eq("train")]
    classes=f.physical_first.map({"toward":0,"away":1,"neither":2}).to_numpy()
    y=f[["pnl4","away_pnl4","pnl8","away_pnl8"]].to_numpy()
    receipts=[];records=[]
    for feature in ["geometry","snapshot","feedback"]:
        x=matrix(f,feature,paths)
        q=estimate_cash(x,y,tr,60)
        obs=tr[np.isfinite(classes[tr])]
        classifier=LogisticRegression(C=.12,max_iter=400)
        classifier.fit(x[obs],classes[obs].astype(int))
        base=classifier.predict_proba(x)
        assert np.array_equal(classifier.classes_,[0,1,2])
        periods=pd.to_datetime(f.day).dt.to_period("W-SUN").astype(str)
        for strategy in ["frozen","weekly","daily"]:
            keys={"frozen":pd.Series("all",index=f.index),"weekly":periods,"daily":f.day}[strategy]
            for group,p in future.groupby(keys):
                idx=p.index.to_numpy();earliest=p.signal.min();start=p.day.min()
                hist=tr if strategy=="frozen" else mature_window(f,earliest,start)
                prob=base[idx].copy();cash=q[idx].copy()
                if strategy!="frozen":
                    cash+=estimate_cash(x,y,hist,180,q)[idx]
                    known=hist[np.isfinite(classes[hist])]
                    amount=np.bincount(classes[known].astype(int),minlength=3)
                    prior=base[known].sum(0)
                    prob*=(amount+20)/(prior+20);prob/=prob.sum(1)[:,None]
                temp=p[["id","day","signal","split"]].copy()
                for j,col in enumerate(["toward4","away4","toward8","away8"]):temp["q_"+col]=cash[:,j]
                for j,col in enumerate(["toward","away","neither"]):temp["first_"+col]=prob[:,j]
                temp["feature"]=feature;temp["strategy"]=strategy;records.append(temp)
                receipts.append(dict(feature=feature,strategy=strategy,group=str(group),rows=len(hist),oldest=f.day.iloc[hist].min(),
                                     newest=f.day.iloc[hist].max(),first_day=start,mature_ns=int((f.deadline.iloc[hist]+100_000_000).max()),first_signal_ns=int(earliest)))
    scores=pd.concat(records,ignore_index=True)
    scores.to_parquet(OUT/"mirror_learned_predictions.parquet",index=False)
    pd.DataFrame(receipts).to_csv(OUT/"mirror_folds.csv",index=False)
    bank=f.merge(scores,on=["id","day","signal","split"],validate="one_to_many")
    accounts=[];quality=[];weeks=[]
    for (split,feat,regime),g in bank.groupby(["split","feature","strategy"]):
        dx=g.physical_first.isin(["toward","away"])
        target=g.physical_first[dx].eq("toward")
        p=g.first_toward[dx]/(g.first_toward[dx]+g.first_away[dx])
        key=dict(split=split,feature=feat,strategy=regime)
        quality.append(dict(**key,n=len(target),rate=target.mean(),auc=roc_auc_score(target,p),brier=np.mean((target.astype(float)-p)**2)))
        for cap in [4,8]:
            qa=g["q_away"+str(cap)].to_numpy();qb=g["q_toward"+str(cap)].to_numpy()
            choose=np.where(qa>qb,-1,1)
            signals={"both_positive_choice":np.where(np.maximum(qa,qb)>0,choose,0),"always_choice":choose,
                     "toward_only_positive":np.where(qb>0,1,0),"away_only_positive":np.where(qa>0,-1,0)}
            for rule,action in signals.items():
                stat,w=trade_row(g,action,cap,calendar[calendar.split.eq(split)].day)
                context=dict(**key,rule=rule,cap=cap)
                accounts.append(dict(**context,**stat));weeks.append(w.rename_axis("week").reset_index().assign(**context))
    pd.DataFrame(quality).to_csv(OUT/"mirror_learned_quality.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"mirror_learned_accounts.csv",index=False)
    pd.concat(weeks,ignore_index=True).to_csv(OUT/"mirror_learned_weekly.csv",index=False)


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet").merge(pd.read_parquet(OUT/"mirror_first.parquet"),on="id",validate="one_to_one")
    full=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    calendar=pd.concat([full,extra],ignore_index=True)
    scores=pd.read_parquet(OUT/"robust_original_pred.parquet").query("seed=='ensemble' and n==1")
    cut=[r for r in json.loads((OUT/"robust_original_receipt.json").read_text())["thresholds"] if r["seed"]=="ensemble"][0]
    mechanics(f,calendar,scores,cut);learned(f,calendar)


if __name__=="__main__":
    with threadpool_limits(limits=2):run()
