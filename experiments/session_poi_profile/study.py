"""Past-only session forecasts, resolved shadow trades, and one-position accounts."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from experiments.adaptive_poi_route.learn import week_interval
from .build import OUT, BASE, PHASES, MIN, boundaries

SESSION_COLS=[p+"_"+v for p in PHASES for v in ("move","range","eff")]
CUT=pd.Timestamp("2026-04-01",tz="UTC").value


def ridge(x,y,mask):
    valid=mask & y.notna()
    a=pd.get_dummies(x,dtype=float).replace([np.inf,-np.inf],np.nan)
    miss=a.isna().astype(float).add_suffix("_missing")
    a=a.fillna(a.loc[valid].median()).fillna(0.)
    z=StandardScaler().fit(a.loc[valid]).transform(a).clip(-5,5)
    z=np.column_stack([z,miss])
    return Ridge(alpha=100.).fit(z[valid],y[valid]).predict(z)


def session_lags(days):
    old=days.set_index(["day","symbol"])[SESSION_COLS]
    previous=(pd.to_datetime(days.day)-pd.offsets.BDay()).dt.strftime("%Y-%m-%d")
    lag=old.reindex(pd.MultiIndex.from_arrays([previous,days.symbol])).reset_index(drop=True)
    return pd.concat([days.reset_index(drop=True),lag.add_prefix("prev_")],axis=1)


def session_forecast(days):
    rows=[]; predictions=[]
    for k,phase in enumerate(PHASES[1:],1):
        past=[c for c in SESSION_COLS if c.split("_")[0] in PHASES[:k]]
        prev=["prev_"+c for c in SESSION_COLS]
        for target in ("range","move"):
            y=days[phase+"_"+target]
            train=days.split.eq("train") & y.notna()
            predictions_by={"constant":np.repeat(y[train].mean(),len(y))}
            for name,cols in [("previous",prev),("earlier",past),("both",past+prev)]:
                predictions_by[name]=ridge(days[cols],y,train)
            for split in ("cal","test"):
                take=days.split.eq(split)&y.notna()
                for name,p in predictions_by.items():
                    estimate=p[take]; actual=y[take].to_numpy()
                    error=np.abs(estimate-actual)
                    base=np.abs(predictions_by["constant"][take]-actual)
                    lo,hi,_=week_interval(pd.Series(base-error,index=days.day[take]))
                    rows.append(dict(split=split,phase=phase,target=target,model=name,n=len(actual),
                         mae=error.mean(),rmse=np.sqrt(np.mean((estimate-actual)**2)),
                         sign_accuracy=(np.sign(estimate)==np.sign(actual)).mean() if target=="move" else np.nan,
                         corr=pd.Series(estimate).corr(pd.Series(actual),method="spearman") if np.ptp(estimate)>0 else np.nan,
                         mae_gain=(base-error).mean(),gain_lo=lo,gain_hi=hi))
                    predictions.extend(zip(days.day[take],[phase]*len(actual),[target]*len(actual),
                                           [name]*len(actual),actual,estimate))
    pd.DataFrame(rows).to_csv(OUT/"phase_scores.csv",index=False)
    pd.DataFrame(predictions,columns=["day","phase","target","model","actual","pred"]).to_csv(OUT/"phase_predictions.csv",index=False)


def historical_features(f):
    parts=[]; last_day={}
    for (day,stage),g in f.groupby(["day","stage"],sort=True):
        g=g.sort_values(["ns","id"]).copy()
        previous=(pd.Timestamp(day)-pd.offsets.BDay()).strftime("%Y-%m-%d")
        key=(g.symbol.iloc[0],stage)
        stamps=g.ns.to_numpy()
        openings=boundaries(day)[g.phase.map({v:i for i,v in enumerate(PHASES)}).to_numpy()]
        previous_record=last_day.get(key,("",np.nan,np.nan))
        for col in ("fade","push"):
            g["yday_"+col]=previous_record[1 if col=="fade" else 2] if previous_record[0]==previous else np.nan
            h=g[g[col].notna()].sort_values([col+"_end","id"])
            ends=h[col+"_end"].to_numpy(); cash=h[col].to_numpy()
            prefix=np.r_[0.,np.cumsum(cash)]
            upper=np.searchsorted(ends,stamps,"left")
            phase_end=np.searchsorted(ends,openings,"left")
            g["prior_phase_"+col]=np.where(phase_end>0,prefix[phase_end]/np.maximum(1,phase_end),np.nan)
            for minutes in (15,60,180):
                low=np.searchsorted(ends,stamps-minutes*MIN,"left")
                n=upper-low
                g[f"h{minutes}_"+col]=np.where(n>0,(prefix[upper]-prefix[low])/np.maximum(n,1),np.nan)
                g[f"n{minutes}_"+col]=n
            if col=="fade":
                pad=np.r_[np.nan,np.nan,cash]
                g["loss2"]=(upper>=2)&(pad[upper]<0)&(pad[upper+1]<0)
                g["gain2"]=(upper>=2)&(pad[upper]>0)&(pad[upper+1]>0)
                g["past_count"]=upper
                g["memory_age_min"]=np.where(upper>0,(stamps-np.r_[-1,ends][upper])/MIN,np.nan)
        last_day[key]=(day,g.fade.mean(),g.push.mean())
        parts.append(g)
    return pd.concat(parts,ignore_index=True)


def design(f,variant):
    cols=["phase","kind","side","remaining","spread","offset","n","prior_visits","previous_peak","older_peak","same_face"]
    x=f[cols].copy()
    x["peak_change"]=f.previous_peak-f.older_peak
    for k in (5,30):
        x[f"move{k}"]=f[f"move{k}"]*f.side
        x[f"range{k}"]=f[f"range{k}"]
    if variant in ("sessions","full"):
        for c in SESSION_COLS+["prev_"+c for c in SESSION_COLS]:
            x[c]=f[c] if c.endswith("range") else f[c]*f.side
    if variant=="full":
        for c in ("fade","push"):
            for prefix in ("h15_","h60_","h180_","prior_phase_","yday_","n60_"):
                x[prefix+c]=f[prefix+c]
        x["loss2"]=f.loss2.astype(int)
        x["age"]=f.memory_age_min
    return x


def book(part,actions,size=None):
    legs=[]
    if size is None: size=np.ones(len(part))
    for arm in set(actions)-{"wait"}:
        ids=np.flatnonzero(actions==arm)
        g=part.iloc[ids]
        stamp=g.delay_sig if arm=="delay" else g.ns
        legs.append(pd.DataFrame(dict(day=g.day,id=g.id,signal=stamp,end=g[arm+"_end"],arm=arm,
            pnl=g[arm]*size[ids],phase=g.phase,n=g.n)))
    if not legs:
        return pd.DataFrame(columns=["day","id","signal","end","arm","pnl","phase","n"])
    trades=pd.concat(legs)
    selected=[]
    for _,g in trades[trades.signal>=0].groupby("day"):
        busy=-1
        for r in g.sort_values(["signal","id"]).itertuples(index=False):
            if r.signal<busy: continue
            selected.append(r)
            busy=r.end if np.isfinite(r.pnl) else np.iinfo(np.int64).max
    return pd.DataFrame(selected,columns=trades.columns)


def policies(g,stage):
    policies={}
    for arm in ["fade","push","wait","push4","fade4"]+(["delay","wide","add"] if stage=="leave" else []):
        policies[arm]=(np.full(len(g),arm,dtype=object),None)
    baseline=np.full(len(g),"fade",dtype=object)
    for replacement in ["wait","push"]+(["delay"] if stage=="leave" else []):
        policies["loss2_"+replacement]=(np.where(g.loss2,replacement,"fade"),None)
    policies["loss2_half"]=(baseline,np.where(g.loss2,.5,1.))
    if stage=="leave":
        policies["loss2_add"]=(np.where(g.loss2,"add","fade"),None)
        policies["loss2_wide"]=(np.where(g.loss2,"wide","fade"),None)
    for window in (15,60,180):
        fade=g[f"h{window}_fade"]; push=g[f"h{window}_push"]
        support=(g[f"n{window}_fade"]>=2)&(g[f"n{window}_push"]>=2)
        a=np.where(support&(push>fade)&(push>0),"push",np.where(support&(fade>0),"fade","wait"))
        policies["recent"+str(window)]=(a,None)
    train=g.split.eq("train") & (g.deadline+100_000_000<CUT)
    for variant in ("local","sessions","full"):
        x=design(g,variant)
        arms=["fade","push","fade4","push4"]+(["delay"] if stage=="leave" else [])
        q=np.asarray([ridge(x,g[a],train) for a in arms]).T
        choice=np.where(q.max(axis=1)>0,np.array(arms)[q.argmax(axis=1)],"wait")
        policies[variant]=(choice,None)
    return policies


def reports(f,days):
    scores=[]; daily=[]; ledgers=[]; groups=[]
    for stage,g in f.groupby("stage"):
        g=g.sort_values(["day","ns","id"]).reset_index(drop=True)
        p=policies(g,stage)
        for split,part in g.groupby("split"):
            dates=days.loc[days.split==split,"day"]
            for scope in ("first","all"):
                sample=part[part.n==1] if scope=="first" else part
                for tag,(act,size) in p.items():
                    led=book(sample,act[sample.index],None if size is None else size[sample.index])
                    sums=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
                    net=sums["sum"].where(sums["size"]==sums["count"])
                    lo,hi,_=week_interval(net)
                    scores.append(dict(split=split,stage=stage,scope=scope,policy=tag,origins=len(sample),
                        opens=len(led),active_days=led.day.nunique(),per_day=len(led)/len(dates),unknown=len(led)-led.pnl.count(),
                        complete_days=net.count(),known_day_sum=net.sum(),net=net.sum(min_count=len(dates)),mean_lo=lo,mean_hi=hi))
                    daily.append(pd.DataFrame(dict(day=dates.to_numpy(),split=split,stage=stage,scope=scope,policy=tag,
                                                    cash=net.to_numpy(),opens=sums["size"].to_numpy())))
                    if split=="test" and tag in ("fade","full","loss2_push","loss2_delay","loss2_wait"):
                        ledgers.append(led.assign(stage=stage,policy=tag,scope=scope))
            categories={"feedback":np.select([part.loss2,part.gain2],["two_losses","two_wins"],"other"),
                 "touches":pd.cut(part.n,[0,1,2,5,np.inf],labels=["1","2","3-5","6+"]),
                 "past_swing":np.select([part.same_face&(part.previous_peak<part.older_peak-.25),
                                    part.same_face&(part.previous_peak>part.older_peak+.25)],["smaller","larger"],"other"),
                 "age_after_losses":np.where(part.loss2,pd.cut(part.memory_age_min,[-.001,5,30,180,np.inf],
                                    labels=["0-5","5-30","30-180","180+"]).astype(str),"other")}
            for name,cats in categories.items():
                for key,block in part.groupby(cats,observed=True):
                    signed=block.fade_status.isin(["TAKE","STOP"])
                    groups.append(dict(stage=stage,split=split,feature=name,value=key,n=len(block),days=block.day.nunique(),
                        fade=block.fade.mean(),push=block.push.mean(),fade4=block.fade4.mean(),push4=block.push4.mean(),
                        delay=block.delay.mean(),add=block["add"].mean(),wide=block.wide.mean(),
                        fade_take=block.loc[signed,"fade_status"].eq("TAKE").mean()))
    pd.DataFrame(scores).to_csv(OUT/"accounts.csv",index=False)
    pd.concat(daily).to_csv(OUT/"daily.csv",index=False)
    pd.concat(ledgers).to_parquet(OUT/"test_ledger.parquet",index=False)
    pd.DataFrame(groups).to_csv(OUT/"conditionals.csv",index=False)


def run():
    f=pd.read_parquet(OUT/"episodes.parquet")
    days=session_lags(pd.read_csv(OUT/"sessions.csv"))
    session_forecast(days)
    f=f.merge(days[["day"]+["prev_"+c for c in SESSION_COLS]],on="day",validate="many_to_one")
    f=historical_features(f)
    f.to_parquet(OUT/"known_states.parquet",index=False)
    reports(f,days)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
