"""Score self-supervised distributions, their downstream transfer and the separate one-slot game."""
import numpy as np
import pandas as pd
from numba import njit

from experiments.poi_selfcrit_90.scores import day_interval
from .data import OUT, HORIZONS, EVENTS, OFFSETS, DISTANCES


ARMS=("prior","geometry","scratch","frozen","ssl","pre","scratch_713","scratch_1457","ssl_713","ssl_1457")


def score(y,p,kind):
    if kind=="event":
        loss=-np.log(np.clip(p[np.arange(len(y)),np.maximum(0,y)],1.e-8,1))
    else:
        cdf=p.cumsum(axis=1)[:,:-1]
        loss=np.mean((cdf-(y[:,None]<=np.arange(cdf.shape[1])))**2,axis=1)
    return np.where(y>=0,loss,np.nan)


def forecasts(f,a,probs):
    y=a["levels"]; ev=a["events"]
    metrics=[];paired=[];by_level=[];calibration=[]
    for task,truth,suffix,h in [
        *((task,y[:,i,j],f"L{j}",h) for i,h in enumerate(HORIZONS) for j,task in enumerate(("endpoint","visited_up","visited_down"))),
        *((name,ev[:,j],f"E{j}",0) for j,name in enumerate(EVENTS))]:
        losses={}
        for arm in ARMS:
            if f"{arm}_{suffix}" not in probs:
                continue
            prob=probs[f"{arm}_{suffix}"]
            if h:
                prob=prob[:,HORIZONS.index(h)]
            losses[arm]=score(truth,prob,"level" if h else "event")
            for phase in ("cal","test"):
                ok=f.split.eq(phase).to_numpy() & (truth>=0)
                metrics.append(dict(task=task,horizon=h,model=arm,split=phase,n=ok.sum(),
                                    unknown=(f.split.eq(phase).sum()-ok.sum()),
                                    loss=np.mean(losses[arm][ok]),accuracy=(prob[ok].argmax(1)==truth[ok]).mean()))
                if not h and arm in ("ssl","geometry","scratch"):
                    for k in range(prob.shape[1]):
                        bins=np.digitize(prob[:,k], [.2,.4,.6,.8])
                        for b in range(5):
                            rows=ok & (bins==b)
                            if rows.any():
                                calibration.append(dict(task=task,model=arm,split=phase,state=k,bin=b,n=rows.sum(),
                                                     predicted=prob[rows,k].mean(),observed=np.mean(truth[rows]==k)))
        for phase in ("cal","test"):
            ok=f.split.eq(phase).to_numpy() & (truth>=0)
            for arm,control in (("ssl","scratch"),("ssl","geometry"),("ssl","prior"),("pre","geometry"),
                                ("frozen","scratch")):
                if arm not in losses: continue
                d=(losses[arm]-losses[control])[ok]
                ci=day_interval(d,f.loc[ok,"date"])
                paired.append(dict(task=task,horizon=h,split=phase,model=arm,control=control,
                                   n=len(d),change=d.mean(),lo=ci[0],hi=ci[1]))
    surface=[]
    for i,h in enumerate(HORIZONS):
        end=probs["ssl_L0"][:,i]
        for j,offset in enumerate(OFFSETS):
            s=1 if offset>0 else -1
            k=int(np.where(DISTANCES==abs(offset))[0][0])
            touch=probs[f"ssl_L{1 if s>0 else 2}"][:,i,k+1:].sum(axis=1)
            direction=1 if s>0 else 2
            g=f[["episode_id","date","split","visit_ns","mid","scale"]].copy()
            g["minutes"],g["offset"],g["price"]=h,offset,g.mid+offset*g.scale
            g["p_end_ge"]=end[:,j+1:].sum(axis=1)
            g["p_visit"]=touch
            known=y[:,i,0]>=0
            g["end_ge"]=np.where(known,y[:,i,0]>j,np.nan)
            g["visited"]=np.where(known,y[:,i,direction]>k,np.nan)
            surface.append(g)
            for split in ("cal","test"):
                rows=g[g.split.eq(split)&known]
                by_level.append(dict(split=split,minutes=h,offset=offset,n=len(rows),
                                     p_end_ge=rows.p_end_ge.mean(),end_ge=rows.end_ge.mean(),
                                     p_visit=rows.p_visit.mean(),visited=rows.visited.mean()))
    pd.concat(surface,ignore_index=True).to_parquet(OUT/"price_map.parquet",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"scores.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_scores.csv",index=False)
    pd.DataFrame(by_level).to_csv(OUT/"levels_summary.csv",index=False)
    pd.DataFrame(calibration).to_csv(OUT/"calibration.csv",index=False)
    states=f.copy()
    for i,name in enumerate(EVENTS):
        states[name]=ev[:,i]
    states["full90"]=y[:,-1,0]>=0
    states.groupby(["split","expansion","large_move","full90"]).size().rename("n").to_csv(OUT/"local_vs_large.csv")
    s=[]
    for phase,grp in states.groupby("split"):
        for e in EVENTS:
            for cls,count in grp[e].value_counts().items():
                s.append(dict(split=phase,event=e,state=cls,n=count))
    pd.DataFrame(s).to_csv(OUT/"state_counts.csv",index=False)
    return states


@njit(cache=True)
def schedule(day,arrival,exit_time,pnl,choose):
    status=np.zeros(len(day),np.int8)
    free=-1; blocked=False
    for i in range(len(day)):
        if i==0 or day[i]!=day[i-1]:
            free=-1;blocked=False
        if not choose[i]:
            continue
        if blocked:
            status[i]=4
        elif arrival[i]<=free:
            status[i]=2
        elif not np.isfinite(pnl[i]):
            status[i]=3;blocked=True
        else:
            free=exit_time[i];status[i]=1
    return status


def marks(d,choose):
    status=schedule(pd.factorize(d.date)[0],d.visit_ns.to_numpy(),d.exit_ns.to_numpy(),d.pnl.to_numpy(),choose)
    # Opportunity accounting: cash zero only when the course of action is known to pay zero.
    # Suppressed later rows after an unknown are a separately reported risk convention.
    cash=np.select([status==1,status==3],[d.pnl,np.nan],default=0.)
    return status,cash


def economics(f,probs):
    base=pd.read_parquet(OUT/"fills.parquet")
    common=f[["episode_id","mid"]].copy()
    for arm in ("ssl","scratch","geometry","frozen"):
        common[arm]=probs[f"{arm}_E3"][:,1]
    base=base.merge(common,on="episode_id",validate="many_to_one")
    base["near_side"]=np.where(base.mid<=(base.low+base.high)*.5,1,-1)
    primary=base[base.latency_ms.eq(100)]
    cal=primary[primary.split.eq("cal")&primary.eligible]
    thresholds={a:float(cal[a].quantile(2/3)) for a in ("geometry","scratch","ssl","frozen")}
    stats=[];paired=[];ledgers=[];null=[]
    for (lat,split),group in base.groupby(["latency_ms","split"]):
        for cohort,subset in (("all",group),("parent_selected",group[group.selected])):
            d=subset.sort_values(["date","visit_ns"]).reset_index(drop=True)
            eligible=d.eligible.to_numpy()
            policies={"WAIT":np.zeros(len(d),bool),"mechanical":eligible}
            policies.update({a:eligible & (d[a].to_numpy()>=cut) for a,cut in thresholds.items()})
            branches={}
            for name,choose in policies.items():
                status,cash=marks(d,choose)
                branches[name]=cash
                opened=(status==1)&d.status.isin(["single","both"]).to_numpy()
                posted=(status==1)|(status==3)
                g=d[opened]
                complete_days=set(d.date)-set(d.loc[status==3,"date"])
                stats.append(dict(split=split,latency_ms=lat,cohort=cohort,rule=name,n=len(d),
                                  eligible=eligible.sum(),proposed=choose.sum(),submitted=posted.sum(),fills=opened.sum(),
                                  unfilled=((status==1)&~opened).sum(),unknown=(status==3).sum(),
                                  overlapping=(status==2).sum(),frozen=(status==4).sum(),known_total=np.nansum(cash),
                                  complete_days=len(complete_days),complete_cash=cash[d.date.isin(complete_days)].sum(),
                                  per_known_fill=g.pnl.mean(),win_rate=g.pnl.gt(0).mean(),markout10=g.markout10.mean(),
                                  stops=g.reason.eq("stop").sum(),targets=g.reason.eq("target").sum(),timers=g.reason.eq("timer").sum(),
                                  double_fills=g.status.eq("both").sum(),longs=g.side.eq(1).sum(),threshold=thresholds.get(name,np.nan)))
                if cohort=="all":
                    q=d[["episode_id","date","visit_ns","selected","side","pnl","reason","ssl","geometry"]].copy()
                    q["status_code"],q["cash"],q["rule"],q["latency_ms"]=status,cash,name,lat
                    ledgers.append(q)
            for ctrl in ("scratch","geometry","mechanical","WAIT"):
                ok=np.isfinite(branches["ssl"])&np.isfinite(branches[ctrl])
                diff=(branches["ssl"]-branches[ctrl])[ok]
                ci=day_interval(diff,d.loc[ok,"date"])
                paired.append(dict(split=split,cohort=cohort,latency_ms=lat,control=ctrl,n=len(diff),delta=diff.sum(),
                                   mean=diff.mean(),lo=ci[0],hi=ci[1]))
            if lat==100:
                rng=np.random.default_rng(713)
                picks=policies["ssl"]
                groups=[(g.index.to_numpy(),int(picks[g.index].sum())) for _,g in d[eligible].groupby(["date","near_side"])]
                totals=[]
                codes=pd.factorize(d.date)[0]
                times=d.visit_ns.to_numpy(); last=d.exit_ns.to_numpy(); cash=d.pnl.to_numpy()
                for _ in range(1000):
                    chosen=np.zeros(len(d),bool)
                    for ids,n in groups:
                        if n:
                            chosen[rng.choice(ids,n,replace=False)]=True
                    accepted=schedule(codes,times,last,cash,chosen)
                    totals.append(cash[accepted==1].sum())
                actual=np.nansum(branches["ssl"])
                null.append(dict(split=split,cohort=cohort,proposals=int(picks.sum()),actual=actual,
                                 median=np.median(totals),p025=np.quantile(totals,.025),p975=np.quantile(totals,.975),
                                 fraction_at_least=np.mean(np.asarray(totals)>=actual-1.e-8)))
    pd.DataFrame(stats).to_csv(OUT/"accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_accounts.csv",index=False)
    pd.DataFrame(null).to_csv(OUT/"matched_random.csv",index=False)
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/"ledger.parquet",index=False)


def main():
    f=pd.read_parquet(OUT/"forecast_index.parquet")
    probs=dict(np.load(OUT/"probabilities.npz"))
    assert probs["ssl_L0"].shape==(len(f),len(HORIZONS),len(OFFSETS)+1)
    forecasts(f,np.load(OUT/"answers.npz"),probs)
    economics(f,probs)


if __name__=="__main__":
    main()
