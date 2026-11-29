"""Learn conditional pass/fade values of a session extreme from earlier spot campaigns only."""
from collections import deque
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .phase_range_minutes import SAVE,ERAS,raw_spot,native_minutes,PHASE
from .phase_hybrid import SOURCE
from .coverage import bounds
from experiments.session_poi_profile.build import boundaries


BASE=["in_london","in_overlap","from_inside","side","log_width","clock","age","gap"]
SCENE=["previous_drift","previous_location","previous_efficiency","previous_distance",
       "earlier_drift","earlier_range","local_range","local_drift","sma_gap","minute_noise","pace","turns"]
MEMORY=["prior_count","prior_pass","prior_fade","prior2_pass","prior2_fade","last_global_pass",
        "prior_wins","same_day_count","same_day_pass","same_day_fade"]
GROUPS={"geometry":BASE,"session":BASE+SCENE,"memory":BASE+MEMORY,"all":BASE+SCENE+MEMORY}


def native_offers():
    parts=[]
    for p in sorted((SOURCE/"quarter_check/days").glob("*.parquet")):
        d=pd.read_parquet(p)
        if not len(d):
            continue
        d=d[(d.source=="sampled") & (d.kind=="edge")].sort_values(["decision_ns","uid"])
        lv=pd.read_parquet(SOURCE/"first_waves"/p.name)
        cols=lv.set_index("uid") if not lv.empty else pd.DataFrame()
        last=-1
        for r in d.itertuples():
            phase=r.phase
            if r.decision_ns<=last:
                continue
            last=r.release
            slot=cols.loc[r.uid]
            parts.append(dict(day=r.date,phase=phase,signal_ms=int(r.decision_ns//10**6),
               center=slot.center,mid=slot.mid,previous_range=4*r.width,side=r.toward,outward=r.outward,
               phase_end_ms=int((r.release-350_000_000)//10**6),**{"pass":r.phase_end_real_pass_100,"reflect":r.phase_end_real_reflect_100}))
    return pd.DataFrame(parts).sort_values("signal_ms")


def assemble(offers,raw):
    t,o,h,l,c=(np.asarray(raw[k]) for k in ("timestamp_ms","open","high","low","close"))
    complete=t+60000
    history={p:deque(maxlen=20) for p in PHASE}
    ordered=deque(maxlen=12)
    rows=[]
    for day,slots in offers.groupby("day",sort=True):
        cl=boundaries(day)//10**6
        index=t.searchsorted(cl)
        pending=[]
        for r in slots.sort_values("signal_ms").to_dict("records"):
            sign=r["side"]
            ph=PHASE.index(r["phase"])
            stamp=r["signal_ms"]
            # Any unresolved shadow from the previous phase waits until its scheduled settlement plus one minute.
            earlier=[v for v in pending if v[0]<stamp]
            new=[v for v in earlier if not v[1]]
            for rec in new:
                history[rec[2]].append(rec[3])
                ordered.append(rec[3])
                rec[1]=True
            j=complete.searchsorted(stamp,"right")-1
            if j<0 or stamp-complete[j]>900000:
                continue
            width=r["previous_range"]/4
            mid=r.get("mid",c[j])
            unit=max(1.,width)
            a,b=index[ph-1:ph+1]
            p=max(0,index[ph-2]) if ph>1 else a
            rec=dict(r,day=day,in_london=int(ph==1),in_overlap=int(ph==2),from_inside=sign*r["outward"],
                     log_width=np.log1p(width),clock=(cl[ph+1]-stamp)/3600000.,age=(stamp-cl[ph])/3600000.,
                     gap=sign*(mid-r["center"])/unit)
            if a<b:
                close=c[a:b]
                distance=np.abs(np.diff(np.r_[o[a],close])).sum()
                rec.update(previous_drift=sign*(close[-1]-o[a])/unit,
                           previous_location=sign*(close[-1]-(h[a:b].max()+l[a:b].min())/2)/unit,
                           previous_efficiency=sign*(close[-1]-o[a])/max(.1,distance),
                           previous_distance=distance/unit)
                if p<a:
                    rec.update(earlier_drift=sign*(c[a-1]-o[p])/unit,earlier_range=(h[p:a].max()-l[p:a].min())/unit)
            if j>=14 and t[j]-t[j-14]==14*60000:
                sl=slice(j-14,j+1)
                dif=np.diff(c[sl])
                nz=np.sign(dif[dif!=0])
                rec.update(local_range=(h[sl].max()-l[sl].min())/unit,local_drift=sign*(c[j]-o[j-14])/unit,
                           sma_gap=sign*(mid-c[sl].mean())/unit,minute_noise=np.median(h[sl]-l[sl])/unit,
                           pace=np.abs(dif).sum()/unit,turns=(nz[1:]!=nz[:-1]).sum())
            old=np.asarray(history[r["phase"]])
            rec["prior_count"]=len(old)
            if len(old):
                rec.update(prior_pass=old[:,0].mean(),prior_fade=old[:,1].mean(),prior2_pass=old[-2:,0].mean(),
                           prior2_fade=old[-2:,1].mean(),prior_wins=(old[:,0]>0).mean())
            if len(ordered):
                rec["last_global_pass"]=ordered[-1][0]
            intraday=[v[3] for v in earlier]
            rec["same_day_count"]=len(intraday)
            if intraday:
                rec.update(same_day_pass=np.mean([v[0] for v in intraday]),same_day_fade=np.mean([v[1] for v in intraday]))
            rec["mature_ms"]=r["phase_end_ms"]+60000
            rows.append(rec)
            if np.isfinite(r["pass"]+r["reflect"]):
                pending.append([rec["mature_ms"],False,r["phase"],[r["pass"]/unit,r["reflect"]/unit]])
        for _,published,phase,v in pending:
            if not published:
                history[phase].append(v)
                ordered.append(v)
    return pd.DataFrame(rows).sort_values("signal_ms").reset_index(drop=True)


def training(data,cols,cut,mode):
    dates=data.signal_ms.to_numpy()
    lower=cut-3*365*86400000
    admitted=(dates>=lower)&(data.mature_ms.to_numpy()<cut)
    z=data.loc[admitted]
    z=z[np.isfinite(z["pass"]+z["reflect"])]
    if len(z)<200:
        return None
    x=z[cols].to_numpy()
    y=z[["pass","reflect"]].to_numpy()/np.maximum(1.,z.previous_range.to_numpy()[:,None]/4)
    # Dollar profitability is retained separately in evaluation. Training in units of frozen session range
    # prevents a single high-price month from setting the scale of every historical update.
    y=np.clip(y,-2.,2.)
    q=np.nanquantile(x,[.05,.5,.95],axis=0)
    q=np.nan_to_num(q)
    scale=np.maximum(q[2]-q[0],.01)
    x=np.clip((x-q[1])/scale,-3.,3.)
    design=np.column_stack([np.ones(len(z)),np.nan_to_num(x)])
    reg=np.eye(design.shape[1])*(len(z)*.012)
    reg[0,0]=0.
    beta=np.linalg.solve(design.T@design+reg,design.T@y)
    assert z.mature_ms.max()<cut
    return q[1],scale,beta,int(z.mature_ms.max()),len(z)


def forecasts(train,tests):
    out=[]
    for venue,f in tests.items():
        z=f[f.day>="2019-01-07"].copy()
        z["dt"]=pd.to_datetime(z.day)
        for cadence in ("pre2019","annual","weekly","daily"):
            if cadence=="pre2019":
                dt=pd.Series(pd.Timestamp("2019-01-07"),index=z.index)
            elif cadence=="annual":
                dt=pd.to_datetime(z.dt.dt.year,format="%Y")
            elif cadence=="weekly":
                dt=z.dt.dt.to_period("W").dt.start_time
            else:
                dt=z.dt
            for family,cols in GROUPS.items():
                pred=np.full((len(z),2),np.nan)
                maturity=np.zeros(len(z),dtype=np.int64)
                train_n=maturity.copy()
                for cutoff,idx in z.groupby(dt).indices.items():
                    cut=cutoff.value//1000000
                    model=training(train,cols,cut,cadence)
                    if model is None:
                        continue
                    loc,scale,beta,last,count=model
                    xs=np.clip((z.iloc[idx][cols].to_numpy()-loc)/scale,-3.,3.)
                    pred[idx]=np.column_stack([np.ones(len(xs)),np.nan_to_num(xs)])@beta
                    maturity[idx]=last
                    train_n[idx]=count
                assert (maturity<z.signal_ms.to_numpy()).all()
                p=z[["day","phase","signal_ms","pass","reflect"]].copy()
                p["estimated_pass"],p["estimated_fade"]=pred.T
                p["last_mature_ms"]=maturity
                p["fit_n"]=train_n
                p["action"]=np.where(pred.max(1)>0,np.where(pred[:,0]>=pred[:,1],1,-1),0)
                out.append(p.assign(venue=venue,family=family,cadence=cadence))
            print(venue,cadence,flush=True)
    return pd.concat(out,ignore_index=True)


def reports(result):
    stats=[]
    for (venue,kind,update),f in result.groupby(["venue","family","cadence"]):
        datefile="spot_M1_mid_scenario" if venue=="spot" else "GC_seconds_to_M1_mid_scenario"
        registry=pd.read_parquet(SAVE/(datefile+".parquet"))
        reg=registry[(registry.kind=="edge") & (registry.organizer=="range") & (registry.phase!="Overlap")]
        for period,left,right in ERAS:
            if period=="2013_18":
                continue
            r=reg[reg.day.between(left,right)]
            if not len(r):
                continue
            g=f[f.day.between(left,right)&f.phase.ne("Overlap")].copy()
            dates=pd.DatetimeIndex(pd.to_datetime(r.day.unique())).sort_values()
            if venue=="spot":
                # The transfer studies the range-confirmation organizer. If the first touch cannot be observed,
                # one cannot infer its state, prospective decision or money.
                bad_days=pd.to_datetime(r.loc[~r.status.isin(["known_skip_prior_range","no_contact","offered"]),"day"].unique())
                found=set(map(tuple,g[["day","phase"]].to_numpy()))
                lost=pd.to_datetime([d for d,ph in r.loc[r.status=="offered",["day","phase"]].to_numpy() if (d,ph) not in found])
                bad_days=bad_days.union(lost)
            else:
                # Native comparison uses the GC recording calendar. Missed upstream candidates and receive
                # timestamps are documented in the source census, so these are observed-opportunity totals.
                bad_days=[]
            g["cash"]=np.where(g.action>0,g["pass"],np.where(g.action<0,g.reflect,0.))
            g["take"]=g.action!=0
            group=g.groupby(pd.to_datetime(g.day)).cash.agg(["sum","count","size"])
            net=group["sum"].where(group["count"]==group["size"]).reindex(dates,fill_value=0.)
            net.loc[net.index.isin(bad_days)]=np.nan
            opens=g.groupby(pd.to_datetime(g.day))["take"].sum().reindex(dates,fill_value=0)
            wk=net.groupby(dates.to_period("W")).agg(["sum","size","count"])
            w=wk["sum"].where(wk["size"]==wk["count"])
            if not len(w):
                continue
            lo,hi=bounds(w)
            stats.append(dict(venue=venue,family=kind,update=update,era=period,dates=len(dates),known=net.count(),
                      net=net.sum(),median_week=w.median(),known_weeks=w.count(),calendar_weeks=len(w),lower=lo,upper=hi,
                      green=(w>0).sum(),trades=opens.sum(),days_two=(opens>=2).sum(),flat_days=(opens==0).sum(),
                      worst_day=net.min(),without_best3=net.sum()-net.nlargest(3).sum()))
    pd.DataFrame(stats).to_csv(SAVE/"scenario_scores.csv",index=False)


def run(refresh=False):
    files={v:SAVE/("scenario_"+v+".parquet") for v in ("spot","gc")}
    if refresh or not files["spot"].exists():
        f=pd.read_parquet(SAVE/"spot_M1_mid_scenario.parquet")
        raw,_=raw_spot()
        assemble(f[(f.kind=="edge")&(f.organizer=="range")&(f.status=="offered")],raw).to_parquet(files["spot"],index=False)
    if refresh or not files["gc"].exists():
        native=native_offers()
        raw,_=native_minutes()
        assemble(native,raw).to_parquet(files["gc"],index=False)
    source={v:pd.read_parquet(p) for v,p in files.items()}
    with threadpool_limits(limits=1):
        variants=forecasts(source["spot"],source)
    variants.to_parquet(SAVE/"scenario_predictions.parquet",index=False)
    reports(variants)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--refresh",action="store_true")
    run(p.parse_args().refresh)
