"""Secondary entry diagnostic on the actual clocks, including Asia outside the old offer bank."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import asof,dates,tape
from experiments.brick_risk_player.learn import split
from experiments.brick_risk_player.paths import LAT,NS
from .calendar import active_clocks,MIN
from .events import week_interval
from .native import OUT,load_grid

RULES=("pretrend","first_break","state5")


def bracket(data,signal,side):
    raw,t,b,a,seg=data
    entry=signal+LAT;deadline=entry+15*MIN
    start=asof(raw,t,seg,signal);i=asof(raw,t,seg,entry)
    if start<0 or i<0 or seg[start]!=seg[i]:return np.nan,-1,"entry_missing"
    end=t.searchsorted(deadline,"left")
    liquid=b if side==1 else a
    basis=a[i] if side==1 else b[i]
    values=side*(liquid[i:end]-basis)
    hit=np.flatnonzero((values>=40)|(values<=-20))
    if len(hit):
        j=i+hit[0]
        trigger=max(entry,t[j])
        reason="take" if values[hit[0]]>=40 else "stop"
    else:
        trigger=deadline;reason="timer"
    due=trigger+LAT
    j=asof(raw,t,seg,due)
    if j<i or seg[j]!=seg[i]:return np.nan,-1,"support_gap"
    return float(side*(liquid[j]-basis))/10,int(due),reason


def market_calls(data,stamp,past,midnight):
    raw,t,b,a,seg=data
    out={n:(-1,0,"no_setup") for n in RULES}
    if past is None:return {n:(-1,0,"no_prefix") for n in RULES}
    s=stamp
    i=asof(raw,t,seg,s)
    if i<0 and midnight:
        begin=t.searchsorted(s,"left");limit=t.searchsorted(s+NS,"right")
        valid=np.flatnonzero(seg[begin:limit]>=0)
        if len(valid):
            i=begin+valid[0];s=int(t[i])
    if i<0:return {n:(-1,0,"open_missing") for n in RULES}
    if abs(past.dx)>=1 and past.efficiency>=.5:
        out["pretrend"]=(s,int(np.sign(past.dx)),"incoming_trend")
    upper=int(round(past.high*20));lower=int(round(past.low*20))
    boundary=stamp+5*MIN
    end=t.searchsorted(boundary,"left")
    cut=np.flatnonzero(seg[i:end]!=seg[i])
    last=i+cut[0] if len(cut) else end
    mid=b[i:last]+a[i:last]
    above=mid>=upper+6;below=mid<=lower-6
    touches=np.flatnonzero(above|below)
    if len(touches):
        k=touches[0]
        out["first_break"]=(max(s,int(t[i+k])),1 if above[k] else -1,"first_outside")
    jj=asof(raw,t,seg,boundary-1)
    if len(cut) or jj<i or seg[jj]!=seg[i]:
        out["state5"]=(-1,0,"monitor_gap")
        if not len(touches):out["first_break"]=(-1,0,"monitor_gap")
        return out
    if above[-1] or below[-1]:
        out["state5"]=(boundary,1 if above[-1] else -1,"held_outside")
    elif bool(above.any())!=bool(below.any()):
        if above.any() and lower<=mid[-1]<=upper-6:
            out["state5"]=(boundary,-1,"returned_inside")
        if below.any() and lower+6<=mid[-1]<=upper:
            out["state5"]=(boundary,1,"returned_inside")
    return out


def events_for_day(job):
    day,events=job
    data=tape(day);rows=[]
    for stamp,bundle,shift,past in events:
        from types import SimpleNamespace
        calls=market_calls(data,stamp,SimpleNamespace(**past) if past is not None else None,
                           stamp==pd.Timestamp(day,tz="UTC").value)
        for rule,(s,side,setup) in calls.items():
            r=dict(day=day,clock="+".join(bundle),stamp=stamp,shift=shift,rule=rule,signal_ns=s,side=side,setup=setup)
            for label,sgn in (("follow",side),("mirror",-side)):
                cash,end,why=bracket(data,s,sgn) if s>=0 else (np.nan,-1,"no_request")
                r.update({label:cash,label+"_end":end,label+"_exit":why})
            rows.append(r)
    return pd.DataFrame(rows)


def account(group,label):
    count=unknown=0;occupied=-1;cash=0.
    for r in group[group.signal_ns.ge(0)].sort_values(["signal_ns","stamp","clock"]).itertuples():
        if r.signal_ns<occupied:continue
        value=getattr(r,label);count+=1
        if np.isfinite(value):
            cash+=value;occupied=getattr(r,label+"_end")
        else:
            occupied=r.signal_ns+15*MIN+2*LAT;unknown+=1
    return dict(n=count,net=cash,unknown=unknown)


def main():
    grid=load_grid()
    pre=grid[(grid.h==5)&grid.supported].set_index("start")
    symbols=grid.groupby("day").symbol.first().to_dict()
    jobs=[]
    for d in dates():
        moments=[]
        for stamp,bundle in active_clocks(d):
            for shift in (-25,0,25):
                start=stamp+shift*MIN
                # A control scheduled on the preceding UTC file cannot be replayed through
                # the current file. Tokyo's actual call uses the previous day's completed bar.
                if start<pd.Timestamp(d,tz="UTC").value:continue
                key=start-5*MIN
                s=pre.loc[key] if key in pre.index else None
                prior=(s[["dx","efficiency","high","low"]].to_dict() if s is not None and s.symbol==symbols[d] else None)
                moments.append((start,bundle,shift,prior))
        jobs.append((d,moments))
    with ProcessPoolExecutor(3) as pool:
        raw=pd.concat(list(pool.map(events_for_day,jobs)),ignore_index=True)
    raw["part"]=split(raw.day)
    raw.to_parquet(OUT/"clock_trade_trials.parquet",index=False)
    named=raw.assign(name=raw.clock.str.split("+",regex=False)).explode("name")
    summaries=[];accounts=[];diagnosis=[]
    for part,g in [*raw.groupby("part"),("test",raw[~raw.part.isin(["fit","july"])]),("all",raw)]:
        fs=named[named.day.isin(g.day)]
        for (name,shift,rule),z in fs.groupby(["name","shift","rule"]):
            ask=z[z.signal_ns>=0];paired=ask.dropna(subset=["follow","mirror"])
            lo,hi=week_interval((paired.follow-paired.mirror)/2,paired.day)
            summaries.append(dict(part=part,clock=name,shift=shift,rule=rule,scheduled=len(z),
                no_prefix=(z.setup=="no_prefix").sum(),monitor_unknown=z.setup.isin(["open_missing","monitor_gap"]).sum(),
                n=len(ask),unknown=ask.follow.isna().sum(),net=ask.follow.sum(),mirror_n=len(ask),
                mirror_unknown=ask.mirror.isna().sum(),mirror_net=ask.mirror.sum(),
                mean=ask.follow.mean(),mirror_mean=ask.mirror.mean(),
                delta_to_coin=((paired.follow-paired.mirror)/2).mean(),week_lo=lo,week_hi=hi,
                without_best2=ask.follow.sum()-ask.follow.nlargest(2).sum(),wins=ask.follow.gt(0).sum()))
        for (shift,rule),z in g.groupby(["shift","rule"]):
            for label in ("follow","mirror"):
                daily=[account(v,label) for _,v in z.groupby("day")]
                df=pd.DataFrame(daily)
                accounts.append(dict(part=part,rule=rule,shift=shift,side=label,
                    n=df.n.sum(),unknown=df.unknown.sum(),net=df.net.sum(),days=len(df),
                    full_days=df.unknown.eq(0).sum(),full_net=df.loc[df.unknown.eq(0),"net"].sum()))
        for (slot,setup),z in fs[(fs.rule=="state5")&(fs["shift"]==0)&(fs.signal_ns>=0)].groupby(["name","setup"]):
            diagnosis.append(dict(part=part,clock=slot,setup=setup,n=len(z),unknown=z.follow.isna().sum(),
                                  net=z.follow.sum(),mirror=z.mirror.sum()))
    pd.DataFrame(summaries).to_csv(OUT/"clock_trades.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"clock_accounts.csv",index=False)
    pd.DataFrame(diagnosis).to_csv(OUT/"accept_reject.csv",index=False)


if __name__=="__main__":main()
