"""Forward calibration of adverse native excursions and executable stop-width ablations."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .features import OUT
from .event_models import read,TIERS
from .models import encode,forecasts,partition
from .risk_paths import RISK
from .attribution import interval
from .evaluate import ledger
from .event_eval import expand


def quantiles(f,y,p_full,p_geom):
    dates=f.date.to_numpy();unique=np.unique(dates)
    phases=f.phase.to_numpy();unit=f.unit.to_numpy()
    out={q:{k:np.full(len(f),np.nan) for k in ("session","unit","geometry","flow")} for q in (.8,.9)}
    for j,day in enumerate(unique):
        if j<15: continue
        before=(dates<day)&(dates>=unique[max(0,j-40)])&np.isfinite(y)
        for ph in ("London","Overlap","NY"):
            hist=before&(phases==ph);here=(dates==day)&(phases==ph)
            if hist.sum()<80:continue
            for q,arrays in out.items():
                arrays["session"][here]=np.quantile(y[hist],q)
                arrays["unit"][here]=unit[here]*np.quantile(y[hist]/unit[hist],q)
                for kind,p in (("geometry",p_geom),("flow",p_full)):
                    residual=np.log1p(y[hist])-p[hist]
                    arrays[kind][here]=np.maximum(0.,np.expm1(p[here]+np.quantile(residual,q)))
    return out


def run():
    f=read()
    r=pd.concat([pd.read_parquet(p) for p in sorted(RISK.glob("*.parquet"))],ignore_index=True)
    assert set(r.uid)==set(f.uid)
    f=f.merge(r,on="uid",validate="one_to_one")
    f["split"]=f.date.map(partition)
    cutoff=f.date.map({d:pd.Timestamp(d+" 16:00",tz="Europe/London").value for d in f.date.unique()})
    f["phase"]=np.where(f.nyhour<8+1/3,"London",np.where(f.decision_ns<cutoff,"Overlap","NY"))
    test=f.split!="train";g=f[test].reset_index(drop=True)
    wk=pd.to_datetime(g.date).dt.to_period("W").astype(str)
    x1=encode(f,TIERS["geometry"]);x2=encode(f,TIERS["full"])
    details=[];buckets=[];saved={}
    for side in ("with","against"):
        for name in ("30s_mae","120s_mae","event_mae","event_risk_to2"):
            y=f[side+"_"+name].to_numpy()
            gpred=forecasts(x1,f,np.log1p(y))[test,1]
            fpred=forecasts(x2,f,np.log1p(y))[test,1]
            value=y[test]
            curves=quantiles(g,value,fpred,gpred)
            for q,arms in curves.items():
                if name=="event_risk_to2":saved[side,q]=arms
                for split in ("test","sep"):
                    for kind,a in arms.items():
                        selected=(g.split==split).to_numpy()&np.isfinite(value)&np.isfinite(a)
                        err=value-a
                        pin=np.maximum(q*err,(q-1)*err)
                        ref=value-arms["session"]
                        loss0=np.maximum(q*ref,(q-1)*ref)
                        grouped=pd.Series((loss0-pin)[selected]).groupby(wk[selected].to_numpy()).mean()
                        lo,hi,mn,mx=interval(grouped)
                        details.append(dict(side=side,target=name,q=q,split=split,method=kind,n=selected.sum(),
                                            coverage=np.mean(value[selected]<=a[selected]+1e-8),pinball=pin[selected].mean(),
                                            allowance=a[selected].mean(),weekly_gain=grouped.mean(),lo=lo,hi=hi,
                                            loo_min=mn,loo_max=mx))
                    # Within-period descriptive quartiles: do forecast levels have trader-scale meaning?
                    if q==.8:
                        mask=(g.split==split).to_numpy()&np.isfinite(value)&np.isfinite(arms["flow"])
                        av=arms["flow"][mask];v=value[mask]
                        cat=np.searchsorted(np.quantile(av,[.25,.75]),av)
                        for code,tag in ((0,"low25"),(2,"high25")):
                            ids=cat==code
                            buckets.append(dict(side=side,target=name,split=split,bin=tag,rows=sum(ids),
                                                allowance=np.median(av[ids]),actual_median=np.median(v[ids]),
                                                actual_q80=np.quantile(v[ids],.8),coverage=np.mean(v[ids]<=av[ids]+1e-8)))
    pd.DataFrame(details).to_csv(OUT/"risk_quantiles.csv",index=False)
    pd.DataFrame(buckets).to_csv(OUT/"risk_regimes.csv",index=False)
    predictions=pd.read_parquet(OUT/"event_ridge.parquet").set_index("uid").loc[g.uid]
    a=predictions.full_with_fixed_day.to_numpy();b=predictions.full_against_fixed_day.to_numpy()
    same=a>=b;rank=np.maximum(a,b)
    st=g.unit.to_numpy()
    choices={"one":np.ones(len(g),int),"two":np.full(len(g),2),"four":np.full(len(g),4)}
    for q in (.8,.9):
        for kind in ("session","unit","geometry","flow"):
            budget=np.where(same,saved["with",q][kind],saved["against",q][kind])
            choices[f"{kind}_{int(q*100)}"]=np.clip(np.floor(np.nan_to_num(budget/st,nan=2.)+.5),1,4).astype(int)
    cash=np.column_stack([np.where(same,g[f"with_t2_s{k}_cash"],g[f"against_t2_s{k}_cash"]) for k in (1,2,3,4)])
    missing=~np.isfinite(cash).all(axis=1)
    material=g[["uid","date","decision_ns","y_deadline","unit","phase"]].copy()
    material["rank"]=rank;material["with_side"]=same
    for j in range(4):material[f"stop{j+1}_cash"]=cash[:,j]
    for kind,k in choices.items():material[kind]=k
    material.to_parquet(OUT/"risk_decisions.parquet",index=False,compression="zstd")
    results=[];weekrows=[];dayrows=[]
    for kind,k in choices.items():
        marked=cash[np.arange(len(g)),k-1]
        for exposure in ("one_ounce","bounded_initial_risk"):
            size=np.minimum(1.,2./k) if exposure=="bounded_initial_risk" else np.ones(len(g))
            panel=g[["uid","decision_ns","date"]].copy()
            panel["cash"]=np.where(missing,np.nan,marked*size)
            panel["end"]=np.maximum(g.y_deadline,g.decision_ns+350_000_000)+350_000_000
            d,tr=ledger(panel,rank,"cash","end",sorted(g.date.unique()))
            d["split"]=d.date.map(partition);tr["split"]=tr.date.map(partition)
            rr,ww=expand(d,tr,dict(model=kind,fit="day",arm=exposure,lat=100,control="equal_clock"))
            results.extend(rr);weekrows.extend(ww)
            dayrows.append(d.assign(model=kind,arm=exposure))
    pd.DataFrame(results).to_csv(OUT/"risk_stop_accounts.csv",index=False)
    pd.concat(weekrows).to_csv(OUT/"risk_stop_weeks.csv",index=False)
    pd.concat(dayrows,ignore_index=True).to_parquet(OUT/"risk_stop_daily.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
