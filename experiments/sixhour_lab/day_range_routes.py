"""Return to yesterday's edge or continue outward after a volatility-scaled excursion."""
import json
import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from .legacy_day_edges import SAVE,source
from .legacy_gc import DEST
from .weekly import scores


@njit
def origins(t,day,cl,hi,lo,atr,slope,phase,eligible,factor,confirmation):
    rows=np.empty((len(t)//2+1,12))
    n=0
    direction=0
    tests=0
    distance=peak=travel=0.
    start=0
    used=False
    for i in range(1,len(t)):
        changed=day[i]!=day[i-1]
        if changed:
            tests=0
        active=eligible[i] and phase[i]>0 and np.isfinite(hi[i]+lo[i]+atr[i]) and atr[i]>0.
        interrupted=changed or t[i]-t[i-1]!=180000 or phase[i]!=phase[i-1]
        if not active or interrupted:
            direction=0
            continue
        side=1 if cl[i]>hi[i] else (-1 if cl[i]<lo[i] else 0)
        edge=hi[i] if side>0 else lo[i]
        if side==0:
            direction=0
            continue
        if side!=direction:
            # Start only on an observed crossing with a previous decision at or inside this edge.
            if side*(cl[i-1]-edge)>0:
                continue
            tests+=1
            direction=side
            start=i
            distance=factor*atr[i]
            travel=abs(cl[i]-cl[i-1])
            peak=max(0.,side*(cl[i]-edge))
            used=False
        else:
            travel+=abs(cl[i]-cl[i-1])
            peak=max(peak,side*(cl[i]-edge))
        current=side*(cl[i]-edge)
        if used or peak<distance or (confirmation and peak-current<.5*distance):
            continue
        # Both target edges must be genuinely ahead of the entry clock.
        if current<=0.:
            continue
        used=True
        rows[n]=np.array([float(i),side,edge,distance,peak/distance,current/distance,
                  (t[i]-t[start])/60000.,side*(cl[i]-cl[start-1])/max(.01,travel),
                  float(tests),(hi[i]-lo[i])/distance,slope[i]*side,float(phase[i])])
        n+=1
    return rows[:n]


@njit
def resolve(idx,side,edge,t,day,cl,phase):
    rows=np.full((len(idx),2),-1,np.int64)
    for k,i in enumerate(idx):
        room=side[k]*(cl[i]-edge[k])
        for j in range(i+1,len(t)):
            if day[j]!=day[i] or t[j]-t[j-1]!=180000:
                break
            move=side[k]*(cl[j]-cl[i])
            target=1 if move>=room else (0 if move<=-room else 2)
            if target!=2 or phase[j]!=phase[i]:
                rows[k,0]=j
                rows[k,1]=target
                break
    return rows


BASE=["room_atr","phase","minutes_sin","minutes_cos","width_unit"]
PATH=[*BASE,"peak_unit","current_unit","elapsed","efficiency","tests","signed_slope","side"]


def samples():
    f,_=source()
    native=pd.read_parquet(DEST/"schedule.parquet").set_index("available_ms")
    native_days=set(native.day)
    t,day,cl,hi,lo,atr,slope,phase,eligible=tuple(f[n].to_numpy() for n in
                                ("available_ms","utc","close","hi","lo","atr","slope","phase","eligible"))
    arrays=[]
    for bank,shift in (("previous",0.),("shift_up",.25),("shift_down",-.25)):
        h,l=hi+shift*(hi-lo),lo+shift*(hi-lo)
        for scale in (1.,2.,4.):
            for confirmed in (False,True):
                o=origins(t,day,cl,h,l,atr,slope,phase,eligible,scale,confirmed)
                g=pd.DataFrame(o,columns=["i","side","edge","unit","peak_unit","current_unit","elapsed",
                                          "efficiency","tests","width_unit","signed_slope","phase"])
                i=g.i.to_numpy(dtype=np.int64)
                j,target=resolve(i,g.side.to_numpy(),g.edge.to_numpy(),t,day,cl,phase).T
                safe=np.maximum(0,j)
                known=j>=0
                g["signal"]=t[i]
                g["known_ms"]=np.where(known,t[safe]+60000,-1)
                g["target"]=target
                g["day"]=pd.to_datetime(day[i],unit="D")
                g["room_atr"]=g.current_unit*g.unit/atr[i]
                minutes=t[i]%86400000/60000.
                g["minutes_sin"]=np.sin(minutes*2*np.pi/1440)
                g["minutes_cos"]=np.cos(minutes*2*np.pi/1440)
                g["bank"]=bank
                g["scale"]=scale
                g["confirm"]=confirmed
                q0=native.reindex(t[i])
                q1=native.reindex(t[safe])
                g["native_day"]=g.day.dt.strftime("%Y-%m-%d").isin(native_days)
                for market in ("spot","gc"):
                    if market=="spot":
                        entry_ok=f.fill_ok.to_numpy()[i]
                        ok=known & entry_ok & f.fill_ok.to_numpy()[safe]
                        bid,ask=f.bid.to_numpy(),f.ask.to_numpy()
                        long,short=bid[safe]-ask[i],bid[i]-ask[safe]
                    else:
                        entry_ok=(q0.dec_seg.ge(0)&q0.fill_seg.eq(q0.dec_seg)).to_numpy()
                        ok=known & entry_ok & (q1.dec_seg.ge(0)&q1.fill_seg.eq(q1.dec_seg)).to_numpy()
                        long=q1.fill_bid.to_numpy()-q0.fill_ask.to_numpy()
                        short=q0.fill_bid.to_numpy()-q1.fill_ask.to_numpy()
                    g[market+"_entry"]=entry_ok
                    g[market+"_extend"]=np.where(ok,np.where(g.side>0,long,short),np.nan)
                    g[market+"_return"]=np.where(ok,np.where(g.side>0,short,long),np.nan)
                arrays.append(g)
    result=pd.concat(arrays,ignore_index=True)
    result.to_parquet(SAVE/"route_paths.parquet",index=False)
    return result


def evaluate(g,calendar,policy,period,market):
    g=g.sort_values("signal")
    if market=="gc":
        g=g[g.native_day]
    g=g[g[market+"_entry"]]
    choice=g[policy].to_numpy()
    known=g.known_ms.to_numpy()
    ts=g.signal.to_numpy()
    dates=g.day.to_numpy()
    pnl=np.where(choice==1,g[market+"_extend"],g[market+"_return"])
    last_day=None
    unavailable=0
    blocked=0
    order=[]
    for i in range(len(g)):
        if last_day!=dates[i]:
            last_day=dates[i]
            blocked=0
        if choice[i]<0 or ts[i]<blocked:
            continue
        order.append(i)
        if np.isfinite(pnl[i]):
            # The current exit and a fresh entry cannot use the same decision clock.
            blocked=known[i]
        else:
            unavailable+=1
            blocked=np.iinfo(np.int64).max
    ix=np.asarray(order,dtype=int)
    a=pd.DataFrame(dict(day=dates[ix],pnl=pnl[ix]))
    grouped=a.groupby("day").pnl
    cash=grouped.sum().where(grouped.count()==grouped.size()).reindex(calendar,fill_value=0.)
    opens=grouped.size().reindex(calendar,fill_value=0)
    return dict(period=period,market=market,policy=policy,unresolved_orders=unavailable,**scores(cash,opens))


def run():
    SAVE.mkdir(exist_ok=True)
    file=SAVE/"route_paths.parquet"
    all_cases=pd.read_parquet(file) if file.is_file() else samples()
    spot_dates=upstream_dates()
    native_dates=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(DEST/"schedule.parquet",columns=["day"]).day.unique()))
    periods=(("2019_21","2019-01-01","2021-12-31"),("2022_24","2022-01-01","2024-12-31"),
             ("late_source","2025-01-01","2026-09-10"),("cal","2026-04-01","2026-05-31"),
             ("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10"))
    outcomes=[]
    scores_out=[]
    for (bank,scale,confirmed),g in all_cases.groupby(["bank","scale","confirm"],sort=True):
        g=g.reset_index(drop=True)
        g["always_extend"]=1
        g["always_return"]=0
        g["WAIT"]=-1
        learned=bank=="previous" and scale==2.
        if learned:
            predict(g)
        for period,start,stop in periods:
            part=g[g.day.between(start,stop)]
            resolved=part[part.target>=0]
            r=dict(bank=bank,scale=scale,confirm=confirmed,period=period,opportunities=len(part),days=part.day.nunique(),
                   known=len(resolved),returns=(resolved.target==0).sum(),extensions=(resolved.target==1).sum(),
                   phase_end_before_either=(resolved.target==2).sum(),unknown=(part.target<0).sum())
            if learned and len(resolved):
                for tag in ("base","path"):
                    cols=[tag+"_p"+str(k) for k in (0,1,2)]
                    good=resolved.dropna(subset=cols)
                    if len(good):
                        prob=good[cols].to_numpy(float)
                        yy=good.target.to_numpy(int)
                        r[tag+"_n"]=len(good)
                        r[tag+"_brier3"]=np.square(prob-np.eye(3)[yy]).sum(1).mean()
            outcomes.append(r)
            for market,dates in (("spot",spot_dates),("gc",native_dates)):
                cal=dates[(dates>=start)&(dates<=stop)].sort_values()
                if not len(cal):
                    continue
                policies=["always_extend","always_return","WAIT"]+(["base_cash","path_cash","base_side","path_side"] if learned else [])
                for policy in policies:
                    scores_out.append(dict(bank=bank,scale=scale,confirm=confirmed,**evaluate(part,cal,policy,period,market)))
    pd.DataFrame(outcomes).to_csv(SAVE/"route_physical.csv",index=False)
    pd.DataFrame(scores_out).to_csv(SAVE/"route_accounts.csv",index=False)
    print("previous-day local routes",len(all_cases),flush=True)


def upstream_dates():
    from .legacy_gc import upstream
    d=upstream()
    return pd.DatetimeIndex(pd.to_datetime(np.unique((d.time[d.phase>0]-60000)//86400000),unit="D"))


def predict(g):
    g["week"]=g.day.dt.to_period("W-SUN").dt.start_time
    for tag,cols in (("base",BASE),("path",PATH)):
        g[tag+"_cash"]=-1
        g[tag+"_side"]=-1
        for k in (0,1,2):
            g[tag+"_p"+str(k)]=np.nan
        for start,part in g[g.day>="2019-01-01"].groupby("week"):
            cut=start.value//1000000
            # Use at most two years of already settled outcomes for this specific expert.
            fit=g[(g.known_ms<cut)&(g.known_ms>=cut-730*86400000)&(g.target>=0)&g.spot_extend.notna()]
            if len(fit)<125 or fit.target.nunique()<3:
                continue
            kw=dict(max_iter=30,max_leaf_nodes=5,min_samples_leaf=25,l2_regularization=5.,early_stopping=False,random_state=264)
            classifier=HistGradientBoostingClassifier(**kw)
            with threadpool_limits(limits=1):
                classifier.fit(fit[cols],fit.target)
                prob=classifier.predict_proba(part[cols])
                assert np.array_equal(classifier.classes_,[0,1,2])
                g.loc[part.index,[tag+"_p"+str(k) for k in (0,1,2)]]=prob
                g.loc[part.index,tag+"_side"]=np.argmax(prob[:,:2],axis=1)
                money=[]
                for side in ("return","extend"):
                    model=HistGradientBoostingRegressor(**kw)
                    model.fit(fit[cols],fit["spot_"+side])
                    money.append(model.predict(part[cols]))
                money=np.column_stack(money)
                g.loc[part.index,tag+"_cash"]=np.where(money.max(1)>0.,money.argmax(1),-1)
    g.to_parquet(SAVE/("route_forecasts_"+str(bool(g.confirm.iloc[0]))+".parquet"),index=False)


if __name__=="__main__":
    run()
