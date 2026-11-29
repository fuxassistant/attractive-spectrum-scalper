"""Learn only from rechecks that were actually reached; reserve equal origin-clock slots."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT
from .rescue import RESCUE
from .models import encode,forecasts,partition,TRAIN_END
from .event_models import read as origins
from .event_eval import hash_coin
from .evaluate import ledger,weeks


def read():
    cases=pd.concat([pd.read_parquet(p) for p in sorted(RESCUE.glob("*.parquet"))],ignore_index=True)
    state=pd.concat([pd.read_parquet(p) for p in sorted((RESCUE/"states").glob("*.parquet"))],ignore_index=True)
    assert len(cases)==121256 and not cases.duplicated(["uid","tag"]).any()
    assert ((cases.dip_signal<cases.horizon)&(cases.bounce_signal<cases.horizon)).all()
    origin=origins()[["uid","spread_now","tempo","w60_signed","w60_efficiency","w60_activity","dwell_dist"]]
    cases=cases.merge(origin,on="uid",validate="many_to_one").sort_values(["date","decision_ns","tag"]).reset_index(drop=True)
    both=state.merge(cases,on=["uid","tag"],validate="many_to_one")
    assert (both.signal<both.horizon).all()
    assert ((both.stage.eq("dip")&(both.dip_signal==both.signal))|(both.stage.eq("bounce")&(both.bounce_signal==both.signal))).all()
    for q in (both,cases):q["split"]=q.date.map(partition);q["with_dir"]=q.tag.eq("with").astype(float)
    return cases,both


def predict(cases,both):
    reports=[];buckets=[]
    for phase in ("dip","bounce"):
        f=both[both.stage==phase].sort_values(["date","signal","tag"]).copy().reset_index(drop=True)
        f["decision_ns"]=f.signal;f["maturity"]=f.horizon+350_000_000
        f["age"]=np.log1p(f.age)
        geometry=["side","unit","with_dir","age","adverse","low","from_low","dwell_gap","volume_gap","spread"]
        full=geometry+["spread_now","tempo","w60_signed","w60_efficiency","w60_activity","dwell_dist"]+[n for n in f.columns if n.startswith(("s5_","s30_","s60_"))]
        observed=f.reason.ge(0)
        y=f.reason.eq(1).astype(float).where(observed)
        counts=f.groupby(["split","tag"]).agg(n=("uid","size"),mean_depth=("adverse","mean"),mean_worst_depth=("low","mean"))
        print(phase,len(f),flush=True)
        estimates={}
        for name,cols in (("geometry",geometry),("flow",full)):
            x=encode(f,cols)
            for target,v in (("recovery",y),("same",f[phase+"_same"]),("flip",f[phase+"_flip"])):
                yclip=v if target=="recovery" else v.clip(-18,18)
                allp=forecasts(x,f,yclip.to_numpy())
                for i,fit in enumerate(("frozen","day","week")):
                    p=allp[:,i]
                    if target=="recovery":p=np.clip(p,0.,1.)
                    estimates[f"{phase}_{name}_{target}_{fit}"]=p
                    for split in ("cal","test","sep"):
                        mask=f.split.eq(split).to_numpy()&v.notna().to_numpy()&np.isfinite(p)
                        val=v.to_numpy()[mask];pred=p[mask]
                        reports.append(dict(stage=phase,tier=name,target=target,fit=fit,split=split,n=len(val),
                             rank=spearmanr(val,pred).statistic,loss=np.mean((val-pred)**2) if target=="recovery" else np.mean(np.abs(val-pred)),
                             observed=val.mean(),estimate=pred.mean()))
                        if name=="flow" and fit=="day" and split!="cal":
                            cuts=np.quantile(p[f.split.eq("cal")],[.25,.75]);tier=np.searchsorted(cuts,pred)
                            for code,label in ((0,"low"),(2,"high")):
                                q=val[tier==code];buckets.append(dict(stage=phase,target=target,split=split,band=label,n=len(q),
                                     observed=q.mean() if len(q) else np.nan,lo=cuts[0],hi=cuts[1]))
        cols=pd.DataFrame(estimates);keys=f[["uid","tag"]].copy()
        # Emit model heads for test rows only. The origin account sees them at a published recheck.
        keys=pd.concat([keys,cols],axis=1)
        cases=cases.merge(keys[f.date>=TRAIN_END],on=["uid","tag"],how="left",validate="one_to_one")
    pd.DataFrame(reports).to_csv(OUT/"rescue_forecasts.csv",index=False)
    pd.DataFrame(buckets).to_csv(OUT/"rescue_bands.csv",index=False)
    return cases


def overview(cases):
    rows=[]
    for (period,tag),g in cases.groupby(["split","tag"]):
        for stage in ("dip","bounce"):
            sample=g[g[stage+"_signal"]>=0];done=sample[sample.reason>=0]
            rows.append(dict(split=period,tag=tag,stage=stage,offers=len(g),known_origin=g.base.count(),rechecked=len(sample),
                        recheck_share=len(sample)/len(g),known_class=len(done),cash_known=sample[stage+"_same"].count(),
                        recover=done.reason.eq(1).mean(),stop=done.reason.eq(2).mean(),timer=done.reason.eq(0).mean(),
                        solo_same=sample[stage+"_same"].mean(),solo_flip=sample[stage+"_flip"].mean(),
                        base=sample.base.mean(),positive=sample[stage+"_same"].gt(0).mean(),
                        q05=sample[stage+"_same"].quantile(.05),min_pay=sample[stage+"_same"].min()))
    pd.DataFrame(rows).to_csv(OUT/"rescue_events.csv",index=False)


def accounts(cases):
    pred=pd.read_parquet(OUT/"event_ridge.parquet",columns=["uid","full_with_fixed_day","full_against_fixed_day"])
    g=cases[cases.date>=TRAIN_END].merge(pred,on="uid",validate="many_to_one")
    selected=np.where(g.full_with_fixed_day>=g.full_against_fixed_day,"with","against")
    days=sorted(g.date.unique());results=[];wks=[];daysout=[]
    for organizer,mask in (("all_with",g.tag=="with"),("paid_origin",(g.tag==selected)&(np.maximum(g.full_with_fixed_day,g.full_against_fixed_day)>0))):
        f=g[mask].copy().sort_values("decision_ns").reset_index(drop=True)
        # Shared opportunity stream books one shadow at a time. A missing chain ends that day's comparison.
        f["support"]=0.
        allcols=["base","dip_same","dip_flip","bounce_same","bounce_flip"]
        f.loc[f[allcols].isna().any(axis=1),"support"]=np.nan
        f["until"]=np.maximum(f.horizon,f.decision_ns+350_000_000)+350_000_000
        _,slots=ledger(f,np.ones(len(f)),"support","until",days)
        f=f.set_index("uid").loc[slots.uid].reset_index()
        visible=f.base.notna().to_numpy();known=np.isfinite(slots.cash.to_numpy());zero=np.zeros(len(f))
        strategies={"wait":(zero,zero),"base_one":(f.base.to_numpy(),np.ones(len(f))),
                    "base_half":(.5*f.base.to_numpy(),np.ones(len(f)))}
        ladder=.25*f.base.to_numpy()+.25*f.dip_same.to_numpy()+.5*f.bounce_same.to_numpy()
        entries=1+(f.dip_signal>=0).to_numpy().astype(int)+(f.bounce_signal>=0).to_numpy().astype(int)
        strategies["quarter_quarter_half"]=(ladder,entries)
        strategies["nominal_one_one_two"]=(4.*ladder,entries)
        for stage in ("dip","bounce"):
            fires=(f[stage+"_signal"]>=0).to_numpy();same=f[stage+"_same"].to_numpy();flip=f[stage+"_flip"].to_numpy()
            strategies[f"{stage}_same"]=(same,fires.astype(int));strategies[f"{stage}_flip"]=(flip,fires.astype(int))
            strategies[f"{stage}_add_half"]=(.5*(f.base.to_numpy()+same),1+fires.astype(int))
            for name in ("geometry","flow"):
                for fit in ("frozen","day","week"):
                    a=f[f"{stage}_{name}_same_{fit}"].to_numpy();b=f[f"{stage}_{name}_flip_{fit}"].to_numpy()
                    admit=fires&(np.maximum(a,b)>0);original=a>=b
                    cash=np.where(admit,np.where(original,same,flip),0.)
                    strategies[f"{stage}_{name}_{fit}"]=(cash,admit.astype(int))
                    if fit=="day" and name=="flow":
                        coin=hash_coin(f.decision_ns.to_numpy())
                        for control,vec in (("coin",coin),("mirror",~original)):
                            strategies[f"{stage}_{control}"]=(np.where(admit,np.where(vec,same,flip),0.),admit.astype(int))
                        add=fires&(a>0)
                        strategies[f"{stage}_selective_add"]=(.5*f.base.to_numpy()+.5*np.where(add,same,0.),1+add.astype(int))
        for arm,(cash,orders) in strategies.items():
            logs=pd.DataFrame(dict(date=f.date,slot=1,pay=cash,orders=orders,known=known))
            z=logs.groupby("date").agg(slots=("slot","sum"),orders=("orders","sum"),net=("pay","sum"),ok=("known","all")).reindex(days)
            z["slots"]=z.slots.fillna(0);z["orders"]=z.orders.fillna(0);z["net"]=z.net.fillna(0);z["ok"]=z.ok.fillna(True).astype(bool)
            z["unknown"]=~z.ok;z["net"]=z.net.where(z.ok);z["attempts"]=z.orders;z["split"]=[partition(d) for d in days]
            z=z.reset_index();daysout.append(z.assign(organizer=organizer,model=arm))
            for split,part in z.groupby("split"):
                w=weeks(part);v=w.net.dropna();wks.append(w.reset_index().assign(organizer=organizer,model=arm,split=split))
                results.append(dict(organizer=organizer,model=arm,split=split,days=len(part),slots=part.slots.sum(),
                    orders=part.orders.sum(),median_daily_orders=part.orders.median(),known_dates=int(part.ok.sum()),
                    unknown_dates=int(part.unknown.sum()),positive_days=int((part.net>1e-8).sum()),
                    net_known=part.net.sum(),weeks=len(w),known_weeks=len(v),pos_weeks=(v>1e-8).sum(),
                    median_week=v.median(),five_date_median=w.loc[w.n_days==5,"net"].median(),worst_week=v.min(),worst_day=part.net.min()))
    pd.DataFrame(results).to_csv(OUT/"rescue_accounts.csv",index=False)
    pd.concat(wks).to_csv(OUT/"rescue_weeks.csv",index=False)
    pd.concat(daysout).to_parquet(OUT/"rescue_daily.parquet",index=False)


def run():
    f,s=read();overview(f);f=predict(f,s);accounts(f)


if __name__=="__main__":
    with threadpool_limits(1):run()
