"""Can fully matured, earlier session scores identify when to follow or fade first tests?"""
from collections import deque
import numpy as np
import pandas as pd

from .coverage import bounds
from .phase_range_minutes import ERAS, PHASE, SAVE


DESIGNS=("fixed_gc","online20","weekly20","online20_skip_bad","range_neighbors","last252_cases",
         "stored_pre2022","chronological_controls")


def decide(x, minimum=8):
    if len(x)<minimum:
        return 0
    v=np.mean(x,axis=0)
    if np.max(v)<=0:
        return 0
    return 1 if v[0]>=v[1] else -1


def decisions(f):
    f=f.sort_values(["day","phase"]).reset_index(drop=True)
    tags={p:i for i,p in enumerate(PHASE)}
    phase=f.phase.map(tags).to_numpy()
    span=f.previous_range.to_numpy()
    a=f["pass"].to_numpy()
    b=f["reflect"].to_numpy()
    available=f.status.eq("offered").to_numpy()
    cutoffs=pd.to_datetime(f.day)
    week=cutoffs.dt.to_period("W").dt.start_time
    histories={p:deque(maxlen=252) for p in PHASE}
    ranges={p:deque(maxlen=60) for p in PHASE}
    fixed_pre={}
    week_map={}
    snapshots=[]
    for date,group in f.groupby("day",sort=True):
        stamp=pd.Timestamp(date)
        if stamp>=pd.Timestamp("2022-01-03") and not fixed_pre:
            fixed_pre={p:decide([r[2:] for r in history]) for p,history in histories.items()}
        old_updates=[]
        for i in group.index:
            ph=f.phase.iat[i]
            memory=histories[ph]
            old=np.array(memory,float).reshape(-1,4)
            last_range=np.median(ranges[ph]) if len(ranges[ph])>=20 else np.nan
            relative=span[i]/last_range if np.isfinite(last_range) else np.nan
            rr=np.log(max(span[i],.001)) if np.isfinite(span[i]) else np.nan
            full_action=decide(old[:,2:])
            last20=decide(old[-20:,2:])
            wp=(week.iat[i],ph)
            if wp not in week_map:
                week_map[wp]=last20
            local=0
            if len(old)>=35 and np.isfinite(relative) and relative>0 and np.isfinite(rr):
                # Old widths describe executable geometry. Relative size also measures how exceptional
                # this preceding session was versus its own trailing calendar. Outcomes never enter the distance.
                ok=np.isfinite(old[:,0])&np.isfinite(old[:,1])
                dist=np.abs(old[ok,0]-rr)+np.abs(old[ok,1]-np.log(relative))
                near=np.argsort(dist,kind="stable")[:20]
                local=decide(old[ok,2:][near])
            gc={"London":-1,"Overlap":0,"NY":1}[ph]
            gate=0 if not len(old) or np.mean(old[-20:,2 if gc==1 else 3])<=0 else gc
            comparison=1 if ph=="London" else -1 if ph=="NY" else 0
            actions=(gc,last20,week_map[wp],gate,local,full_action,fixed_pre.get(ph,0),comparison)
            snapshots.append(dict(i=i,history_n=len(memory),history_width=last_range,relative=relative,
                                  **dict(zip(DESIGNS,actions))))
            old_updates.append((ph,rr,np.log(relative) if relative>0 else np.nan,a[i],b[i],span[i]))
        for ph,rr,rr_ratio,va,vb,width in old_updates:
            if np.isfinite(va+vb):
                histories[ph].append([rr,rr_ratio,va,vb])
            if np.isfinite(width):
                ranges[ph].append(width)
    return f.join(pd.DataFrame(snapshots).set_index("i"))


def reports(f,venue,organizer):
    out=[]
    banks=[]
    for name in DESIGNS:
        pick=f[name].to_numpy()
        for allow_overlap in ((False,True) if name in ("online20","weekly20","range_neighbors","one_year") else (False,)):
            action=np.where(f.phase.eq("Overlap") & (not allow_overlap),0,pick)
            invited=(action!=0)&f.status.eq("offered")
            net=np.where(invited,np.where(action>0,f["pass"],f["reflect"]),0.)
            # A model has no decision when history is missing. A known WAIT still has a certain zero payout.
            unknown=(action!=0)&~f.status.isin(["known_skip_prior_range","no_contact","offered"])
            net[unknown]=np.nan
            g=f[["day","phase","status","previous_range","relative"]].copy()
            g["net"]=net
            g["sent"]=invited
            g["choice"]=action
            for period,left,right in ERAS:
                v=g[g.day.between(left,right)]
                if not len(v):
                    continue
                d=v.groupby("day").net.agg(["count","size","sum"])
                cash=d["sum"].where(d["count"]==d["size"])
                w=cash.groupby(pd.to_datetime(cash.index).to_period("W")).agg(["sum","count","size"])
                wc=w["sum"].where(w["count"]==w["size"])
                lo,hi=bounds(wc)
                opens=v.groupby("day").sent.sum()
                out.append(dict(venue=venue,organizer=organizer,period=period,rule=name,allow_overlap=allow_overlap,
                      days=len(cash),known_days=cash.count(),net=cash.sum(),median_day=cash.median(),orders=opens.sum(),
                      two_per_day=(opens>=2).sum(),calendar_weeks=len(w),known_weeks=wc.count(),week_median=wc.median(),
                      lower=lo,upper=hi,green_weeks=(wc>0).sum(),green_active_days=((cash>0)&(opens>=2)).sum(),
                      worst=cash.min(),without_best3=cash.sum()-cash.nlargest(3).sum()))
                if name=="fixed_gc" and not allow_overlap:
                    u=v[v.sent&v.net.notna()].copy()
                    u["range_bin"]=pd.cut(u.previous_range,[0,8,16,32,64,128,np.inf],right=False).astype(str)
                    u["relative_bin"]=pd.cut(u.relative,[0,.67,1.5,np.inf],right=False).astype(str)
                    for ref in ("range_bin","relative_bin"):
                        for (ph,group),z in u.groupby(["phase",ref]):
                            banks.append(dict(venue=venue,organizer=organizer,period=period,phase=ph,feature=ref,
                                       group=group,n=len(z),days=z.day.nunique(),mean=z.net.mean(),
                                       median=z.net.median(),q10=z.net.quantile(.1),q90=z.net.quantile(.9)))
    return out,banks


def run():
    results=[]
    groups=[]
    for file in sorted(SAVE.glob("*_mid_scenario.parquet")):
        f=pd.read_parquet(file)
        for mode,g in f[f.kind=="edge"].groupby("organizer"):
            d=decisions(g)
            d.to_parquet(SAVE/(file.stem+"_"+mode+"_choices.parquet"),index=False)
            scores,buckets=reports(d,file.stem,mode)
            results.extend(scores)
            groups.extend(buckets)
    pd.DataFrame(results).to_csv(SAVE/"adaptive_scores.csv",index=False)
    pd.DataFrame(groups).to_csv(SAVE/"cohorts.csv",index=False)


if __name__=="__main__":
    run()
