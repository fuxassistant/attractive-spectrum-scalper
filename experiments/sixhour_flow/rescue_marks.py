"""Replay the joint liquidation account through the paid legs of adverse and confirmed entries."""
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .features import OUT,NS
from .rescue import RESCUE,LAG
from .models import partition
from .evaluate import ledger

SIZES={"base_one":[1.,0,0],"base_half":[.5,0,0],"dip_only":[0,1.,0],"bounce_only":[0,0,1.],
       "half_plus_dip":[.5,.5,0],"half_plus_bounce":[.5,0,.5],"ladder_bounded":[.25,.25,.5],"ladder_literal":[1.,1.,2.]}


def paths(data,r):
    raw,t,b,a,seg=data;marks=[];scheduled=[]
    for stage,signal in (("base",r.decision_ns),("dip",r.dip_signal),("bounce",r.bounce_signal)):
        if signal<0 or (stage!="base" and signal>=r.horizon):scheduled.append(None);continue
        start=signal+LAG;end=max(start,r.terminal)+LAG
        i=index_at(raw,t,seg,start);j=index_at(raw,t,seg,end)
        if i<0 or j<i or seg[i]!=seg[j]:raise AssertionError((r.uid,stage,start,end))
        paid=(a[i] if r.side>0 else b[i])/10.
        scheduled.append((start,end,paid))
    times=[v for z in scheduled if z is not None for v in z[:2]]
    l,u=np.searchsorted(t,[min(times),max(times)],"left");times=np.unique(np.r_[times,t[l:u]])
    for z in scheduled:
        if z is None:marks.append(np.zeros(len(times)));continue
        start,end,paid=z
        ix=np.searchsorted(t,np.minimum(end,times),"right")-1
        quote=(b[ix] if r.side>0 else a[ix])/10.
        marks.append(np.where(times>=start,r.side*(quote-paid),0.))
    curves=np.array(marks);assert np.allclose(curves[:,-1],[r.base,r.dip_same,r.bounce_same])
    return curves,scheduled


def run():
    z=pd.concat([pd.read_parquet(p) for p in sorted(RESCUE.glob("*.parquet"))],ignore_index=True)
    assert ((z.dip_signal<z.horizon)&(z.bounce_signal<z.horizon)).all()
    p=pd.read_parquet(OUT/"event_ridge.parquet",columns=["uid","full_with_fixed_day","full_against_fixed_day"])
    f=z.merge(p,on="uid",validate="many_to_one");f=f[f.date>="2026-06-01"].copy()
    calendar=sorted(f.date.unique())
    keep=(f.tag==np.where(f.full_with_fixed_day>=f.full_against_fixed_day,"with","against"))&(np.maximum(f.full_with_fixed_day,f.full_against_fixed_day)>0)
    f=f[keep].sort_values("decision_ns")
    f["valid"]=np.where(f[["base","dip_same","dip_flip","bounce_same","bounce_flip"]].notna().all(axis=1),0.,np.nan)
    f["release"]=np.maximum(f.horizon,f.decision_ns+350_000_000)+350_000_000
    _,slots=ledger(f,np.ones(len(f)),"valid","release",calendar)
    f=f.set_index("uid").loc[slots.uid].reset_index();rows=[]
    for d,g in f.groupby("date"):
        data=tape(d)
        for r in g.itertuples():
            if r.valid==0.:
                curves,sched=paths(data,r)
            for name,weights in SIZES.items():
                if r.valid==0.:
                    v=np.array(weights)@curves;peak=np.maximum.accumulate(np.maximum(0.,v));dd=np.max(peak-v)
                    pay=v[-1];low=min(0.,v.min());high=max(0.,v.max())
                    qty=sum(w for w,s in zip(weights,sched) if s is not None)
                else:pay=low=high=dd=qty=np.nan
                rows.append(dict(uid=r.uid,date=d,origin=r.decision_ns,recipe=name,net=pay,min_mark=low,max_mark=high,
                                 peak_drawdown=dd,quantity=qty,dip=r.dip_signal>=0,bounce=r.bounce_signal>=0,reason=r.reason))
    allf=pd.DataFrame(rows);allf.to_parquet(OUT/"rescue_marks.parquet",index=False)
    days=[]
    for (d,recipe),g in allf.groupby(["date","recipe"]):
        total=0.;peak=0.;dd=0.;worst=0.;supported=True
        for r in g.sort_values("origin").itertuples():
            if not np.isfinite(r.net):supported=False;break
            dd=max(dd,r.peak_drawdown,peak-total-r.min_mark);worst=min(worst,total+r.min_mark)
            peak=max(peak,total+r.max_mark);total+=r.net
        days.append(dict(date=d,recipe=recipe,split=partition(d),net=total if supported else np.nan,
                         max_drawdown=dd if supported else np.nan,min_equity=worst if supported else np.nan))
    daily=pd.DataFrame(days);daily.to_csv(OUT/"rescue_mark_days.csv",index=False)
    rr=[]
    allf["split"]=allf.date.map(partition)
    for (split,recipe),g in allf.groupby(["split","recipe"]):
        d=daily[(daily.split==split)&(daily.recipe==recipe)];success=g[(g.reason==1)&g.bounce]
        rr.append(dict(split=split,recipe=recipe,n=len(g),unknown=g.net.isna().sum(),peak_units=g.quantity.max(),
                       mean_units=g.quantity.mean(),fifth_trade=g.net.quantile(.05),worst_trade=g.net.min(),
                       adverse_p95=-g.min_mark.quantile(.05),worst_trade_mark=g.min_mark.min(),
                       worst_day_drawdown=d.max_drawdown.max(),worst_day_from_open=d.min_equity.min(),
                       realized_known_days=d.net.sum(),returned_bounce_n=success.net.count(),
                       returned_bounce_adverse_p90=-success.min_mark.quantile(.10)))
    pd.DataFrame(rr).to_csv(OUT/"rescue_mark_risk.csv",index=False)


if __name__=="__main__":run()
