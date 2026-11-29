"""POI vs equidistant mirror and distance-matched randomly visited prices."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .poc import POC
from .event_models import read,GEOM,FLOW
from .features import OUT
from .models import encode,forecasts,partition
from .evaluate import ledger
from .event_eval import expand
from .attribution import interval


def physical_scores(f):
    details=[];diffs=[]
    for keys,g in f.groupby(["kind","split","band"],observed=True):
        cash=g.toward_fixed-g.mirror_fixed
        first=g["first"]
        paired=g.eventual-g.eventual_mirror
        wk=g.groupby("week")
        d=cash.groupby(g.week).mean().dropna()
        lo,hi,mn,mx=interval(d)
        called=g[g.eventual==1].risk_to_touch
        details.append(dict(kind=keys[0],split=keys[1],band=keys[2],rows=len(g),first_known=first.count(),
                           late=g.eventual.mean(),late_mirror=g.eventual_mirror.mean(),
                           first_toward=(first.dropna()==1).mean(),first_away=(first.dropna()==-1).mean(),
                           quiet=(first.dropna()==0).mean(),late_advantage=paired.mean(),cash_toward=g.toward_fixed.mean(),
                           cash_mirror=g.mirror_fixed.mean(),weekly_cash_delta=d.mean(),cash_lo=lo,cash_hi=hi,
                           cash_loo_min=mn,cash_loo_max=mx,p50_risk=called.median(),p90_risk=called.quantile(.9),
                           p99_risk=called.quantile(.99),target_skip=(g.cross-g.eventual).mean()))
    for split,g in f.groupby("split"):
        # Same distance half-dollar, prior range unit, time of day, brick alignment.
        strata=["d_bin","unit_bin","hh","aligned","side"]
        for kind in ("dwell","volume"):
            for tag in ("eventual","first","toward_fixed","toward_runner"):
                z=g[g.kind.isin([kind,"null"])].groupby([*strata,"kind"])[tag].agg(["mean","count"]).unstack()
                both=z["count"][[kind,"null"]].min(axis=1,skipna=False)
                ok=(both>=3)&z["mean"][[kind,"null"]].notna().all(axis=1)
                diff=z["mean"].loc[ok,kind]-z["mean"].loc[ok,"null"]
                diffs.append(dict(split=split,kind=kind,target=tag,weight=both[ok].sum(),strata=ok.sum(),
                                  delta=np.average(diff,weights=both[ok]) if ok.any() else np.nan))
    return details,diffs


def run():
    events=read()
    data=pd.concat([pd.read_parquet(p) for p in sorted(POC.glob("*.parquet"))],ignore_index=True)
    assert set(data.date)==set(events.date)
    data=data.rename(columns={"side":"trade_side"})
    data=data.merge(events,on=["uid","decision_ns","date","unit"],validate="many_to_one")
    data["event_side"]=data.side
    data["side"]=data.trade_side
    data["week"]=pd.to_datetime(data.date).dt.to_period("W").astype(str)
    data["split"]=data.date.map(partition)
    data["band"]=pd.cut(data.dist,[1.49,2.5,4,6,8.001],right=True)
    data["d_bin"]=np.floor(data.dist*2).astype(int)
    data["unit_bin"]=np.minimum(5,np.floor(data.unit*2)).astype(int)
    data["hh"]=(data.nyhour//2).astype(int)
    details,matched=physical_scores(data)
    pd.DataFrame(details).to_csv(OUT/"poc_physical.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"poc_distance_matched.csv",index=False)
    predictions=[]
    for kind,g in data.groupby("kind"):
        g=g.sort_values("decision_ns").reset_index(drop=True)
        g["norm_dist"]=g.dist/g.unit
        for column in ("net","impact","efficiency","signed","gap_to_print"):
            for w in (15,60,300):
                g[f"w{w}_{column}"]*=g.aligned
        for column in ("book_now","book10","book60","book_change","vw_gap","vw_lon"):
            g[column]*=g.aligned
        geom=GEOM+["aligned","dist","norm_dist"]
        profile=[kind+"_"+col for col in ("dwell","visits","dwell_now","approach")]
        for tier,cols in (("geometry",geom),("full",geom+profile+FLOW)):
            x=encode(g,cols)
            for arm in ("fixed","runner"):
                for rel in ("toward","mirror"):
                    y=g[rel+"_"+arm].clip(-25,25).to_numpy()
                    pred=forecasts(x,g,y)
                    for i,fit in enumerate(("frozen","day","week")):
                        g[f"{tier}_{rel}_{arm}_{fit}"]=pred[:,i]
        predictions.append(g[g.split!="train"])
    f=pd.concat(predictions,ignore_index=True).sort_values("decision_ns").reset_index(drop=True)
    f["uid"]=f.uid+"/"+f.kind
    days=sorted(f.date.unique())
    stats=[];weekly=[];ledgers=[]
    for bank in ("dwell","volume","null","either"):
        g=f[f.kind.isin(["dwell","volume"])] if bank=="either" else f[f.kind==bank]
        for arm in ("fixed","runner"):
            for tier in ("geometry","full","always_toward","always_mirror"):
                for fit in (("day","week","frozen") if tier in ("geometry","full") else ("fixed",)):
                    if tier.startswith("always_"):
                        toward=np.full(len(g),tier=="always_toward")
                        rank=1/g.dist.to_numpy()
                    else:
                        a=g[f"{tier}_toward_{arm}_{fit}"].to_numpy()
                        b=g[f"{tier}_mirror_{arm}_{fit}"].to_numpy()
                        rank=np.maximum(a,b); toward=a>=b
                    rows=g[["uid","date","decision_ns"]].copy()
                    pp="toward_"+arm; qq="mirror_"+arm
                    rows["pay"]=np.where(toward,g[pp],g[qq]);rows["end"]=np.where(toward,g[pp+"_end"],g[qq+"_end"])
                    d,tr=ledger(rows,rank,"pay","end",days)
                    d["split"]=d.date.map(partition);tr["split"]=tr.date.map(partition)
                    meta=dict(model=tier,fit=fit,arm=arm,lat=100,control=bank)
                    rr,ww=expand(d,tr,meta);stats.extend(rr);weekly.extend(ww)
                    if tier=="full" and fit=="day": ledgers.append(tr.assign(**meta))
    pd.DataFrame(stats).to_csv(OUT/"poc_accounts.csv",index=False)
    pd.concat(weekly).to_csv(OUT/"poc_weeks.csv",index=False)
    pd.concat(ledgers).to_parquet(OUT/"poc_deals.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
