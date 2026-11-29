"""One-position return entry and risk selection from strictly prior matured shadow cash."""
import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.report import account
from .evaluate import totals,weeks
from .gc_scale import DEST
from .scaled_eval import data,period

START=pd.Timestamp("2026-04-01")
ARMS=("usd4","units4")


def weighted_median(v,w):
    ix=np.argsort(v,kind="stable")
    return v[ix][np.searchsorted(np.cumsum(w[ix]),w.sum()/2,side="left")]


def estimate(hist,cut,recency,style):
    """Cash per proposal. Contextual estimates shrink within historical week before computing the median."""
    t=pd.Timestamp(cut)
    if recency:hist=hist[hist.signal>=(t-pd.Timedelta(weeks=8)).tz_localize("UTC").value]
    if hist.empty:return np.full((8,2),np.nan)
    if style=="mean":
        return np.tile(hist[list(ARMS)].mean().to_numpy(),(8,1))
    week=hist.groupby("week",sort=True)
    keys=sorted(week.groups)
    daily=hist.groupby("week").day.nunique()
    weight=np.array([min(1.,daily[k]/5.) if k==t.to_period("W-SUN").start_time else 1. for k in keys])
    values=np.empty((8,2,len(keys)))
    for j,k in enumerate(keys):
        q=week.get_group(k);mean=q[list(ARMS)].mean().to_numpy()
        values[:,:,j]=mean
        if style=="context":
            for state,part in q.groupby("state"):
                values[int(state),:,j]=(part[list(ARMS)].sum().to_numpy()+4*mean)/(4+len(part))
    out=np.empty((8,2))
    for state in range(8):
        for arm in range(2):out[state,arm]=weighted_median(values[state,arm],weight)
    return out


def actions(x,style,frequency):
    take=[];cache={}
    for day,group in x[x.day>="2026-04-01"].groupby("day",sort=True):
        date=pd.Timestamp(day)
        if frequency=="frozen":cut=START
        elif frequency=="weekly":cut=date.to_period("W-SUN").start_time
        else:cut=date
        if cut not in cache:
            stamp=cut.tz_localize("UTC").value
            eligible=x[(x.signal<stamp)&(x.mature<stamp)&x[ARMS[0]].notna()&x[ARMS[1]].notna()]
            cache[cut]=estimate(eligible,cut,style!="mean",style)
        score=cache[cut][group.state.to_numpy()]
        s=np.argmax(np.nan_to_num(score,nan=-np.inf),axis=1)
        tied=np.isclose(score[:,0],score[:,1],rtol=0,atol=1e-9)
        s[tied]=np.where(group.unit.to_numpy()[tied]<1.,1,0)
        chosen=score[np.arange(len(group)),s]
        kept=np.isfinite(chosen)&(chosen>0)
        take.append(group.assign(cut=str(cut.date()),value_usd4=score[:,0],value_units4=score[:,1],
                        selected=np.where(kept,np.array(ARMS)[s],"wait"),
                        pnl=np.where(kept,np.where(s==0,group.usd4,group.units4),0.),
                        end=np.where(kept,np.where(s==0,group.usd4_end,group.units4_end),-1)))
    return pd.concat(take)


def run():
    f=pd.read_parquet(DEST/"scores.parquet")
    _,out,slots=data()
    costs=out[out.policy_stop.isin(ARMS)].pivot(index=["id","scale"],columns="policy_stop",values="pnl")
    ends=out[out.policy_stop.isin(ARMS)].pivot(index=["id","scale"],columns="policy_stop",values="end").add_suffix("_end")
    both=f.merge(costs.join(ends),on=["id","scale"],validate="one_to_one")
    both["mature"]=both[["usd4_end","units4_end"]].max(axis=1)
    both=both[both.wide & (both.available_vol>0) & (both.bank=="clock")].copy()
    week=pd.to_datetime(both.day).dt.to_period("W-SUN").dt.start_time
    both["week"]=week
    calendars=sorted(slots.day.unique())
    entries=[];totalsrows=[];weeklyrows=[];dailyrows=[]
    for scale,g in both.groupby("scale"):
        tr=g[g.day<"2026-04-01"]
        amount=tr.remain.median();speed=tr.available_vol.median()
        g=g.assign(state=(g.remain>amount).astype(int)*4+(g.minutes>30).astype(int)*2+(g.available_vol>speed).astype(int))
        for freq in ["frozen","weekly","daily"]:
            for style in ["mean","weekly_median","context"]:
                result=actions(g,style,freq)
                result["frequency"]=freq;result["style"]=style
                entries.append(result[["id","day","signal","cut","scale","state","frequency","style","value_usd4","value_units4","selected","pnl","end"]])
                for era,r in result.groupby("period"):
                    dt=np.array(calendars);dt=dt[period(dt)==era]
                    p=r[r.selected!="wait"]
                    ledger=account(p)
                    d=daily_results(ledger,dt);w=weeks(d)
                    tags=dict(period=era,scale=scale,frequency=freq,style=style)
                    totalsrows.append(dict(**tags,possible=len(r),proposed=len(p),used_usd4=ledger.selected.eq("usd4").sum(),
                        used_units4=ledger.selected.eq("units4").sum(),threshold_remain=amount,threshold_vol=speed,**totals(d,w,ledger)))
                    weeklyrows.append(w.reset_index().assign(**tags));dailyrows.append(d.reset_index().assign(**tags))
    folder=DEST/"risk_memory";folder.mkdir(exist_ok=True)
    pd.concat(entries).to_parquet(folder/"decisions.parquet",index=False,compression="zstd")
    pd.DataFrame(totalsrows).to_csv(folder/"accounts.csv",index=False)
    pd.concat(weeklyrows).to_csv(folder/"weekly.csv",index=False)
    pd.concat(dailyrows).to_csv(folder/"daily.csv",index=False)


if __name__=="__main__":run()
