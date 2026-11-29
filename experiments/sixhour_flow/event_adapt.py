"""Use only completed, nonoverlapping shadow probes to update the current day's stance."""
import numpy as np
import pandas as pd
from .features import OUT
from .event_models import read
from .event_eval import scored,expand
from .models import partition


def probe_residuals(f,arm,global_with,global_against):
    dates=f.date.to_numpy()
    ts=f.decision_ns.to_numpy(); lock=f.y_deadline.to_numpy()+350_000_000
    c=f[f"y_with_{arm}_100_cash"].to_numpy(); a=f[f"y_against_{arm}_100_cash"].to_numpy()
    observed=np.column_stack([c,a])
    predicted=np.column_stack([global_with,global_against])
    coef=np.full((len(f),2),np.nan)
    local=np.full((len(f),2),np.nan)
    support=np.zeros(len(f),int)
    prev_session=np.full((len(f),2),np.nan)
    clock=[]
    recent_days=[]
    for d in np.unique(dates):
        ix=np.flatnonzero(dates==d)
        pending=-1
        complete=[]
        if len(recent_days):
            prev_session[ix]=np.mean(recent_days[-3:],axis=0)
        for i in ix:
            if pending>=0 and ts[i]>lock[pending]:
                if np.isfinite(observed[pending]).all():
                    complete.append(pending)
                    clock.append((d,ts[pending],lock[pending],ts[i]))
                pending=-1
            eligible=np.asarray(complete[-12:],dtype=int)
            support[i]=len(eligible)
            if len(eligible)>=3:
                # Mixed with a zero residual prior of eight resolved probes.
                w=.5**((ts[i]-lock[eligible])/(45*60e9))
                resid=np.clip(observed[eligible]-predicted[eligible],-12,12)
                coef[i]=(resid*w[:,None]).sum(axis=0)/(8+w.sum())
                local[i]=(np.clip(observed[eligible],-12,12)*w[:,None]).sum(axis=0)/(8+w.sum())
            if pending<0:
                pending=i
        # The last probe of the day can enter the next observing day only after the horizon.
        if pending>=0 and np.isfinite(observed[pending]).all():complete.append(pending)
        if len(complete):
            recent_days.append(np.mean(np.clip(observed[complete]-predicted[complete],-12,12),axis=0))
    checks=pd.DataFrame(clock,columns=["date","probe","matured","first_use"])
    assert (checks.probe<checks.matured).all() and (checks.matured<checks.first_use).all()
    return coef,local,prev_session,support,checks


def run():
    panel=read().merge(pd.read_parquet(OUT/"event_ridge.parquet"),on="uid",validate="one_to_one")
    panel["split"]=panel.date.map(partition)
    days=sorted(panel.date.unique())
    rows=[];weekly=[];support=[];memory=[]
    for arm in ("fixed","runner"):
        w=panel[f"full_with_{arm}_day"].to_numpy();a=panel[f"full_against_{arm}_day"].to_numpy()
        base=np.column_stack([w,a])
        coef,local,past,n,checks=probe_residuals(panel,arm,w,a)
        checks["arm"]=arm; memory.append(checks)
        known=np.isfinite(coef[:,0])
        coef=np.nan_to_num(coef);past=np.nan_to_num(past)
        direction=(coef[:,0]-coef[:,1])/2
        gate=coef.mean(axis=1)
        policies={"global":base,"recent_full":base+coef,
                  "recent_direction":base+np.column_stack([direction,-direction]),
                  "recent_cost":base+gate[:,None],"last3days":base+.4*past,
                  "yesterday_and_local":base+.4*past+coef,
                  "pure_recent":np.nan_to_num(local),"fade_recent":base-coef}
        for split in ("cal","test","sep"):
            ids=panel.split.eq(split).to_numpy()
            for feature,signal in (("spread_residual",direction),("reward_gate",gate)):
                val=(panel[f"y_with_{arm}_100_cash"]-panel[f"y_against_{arm}_100_cash"]).to_numpy() if feature=="spread_residual" else (
                      panel[f"y_with_{arm}_100_cash"]+panel[f"y_against_{arm}_100_cash"]).to_numpy()/2
                k=ids&known&np.isfinite(val)
                from scipy.stats import spearmanr
                support.append(dict(arm=arm,split=split,feature=feature,probed=int(sum(k)),candidates=int(sum(ids)),
                                    rank=spearmanr(signal[k],val[k]).statistic))
        for tag,p in policies.items():
            d,tr=scored(panel,p[:,0]>=p[:,1],arm,100,np.max(p,axis=1),days)
            rs,ws=expand(d,tr,dict(model="profile",fit="intraday",arm=arm,lat=100,control=tag))
            rows.extend(rs);weekly.extend(ws)
            if tag in ("global","recent_full","last3days","fade_recent"):
                d,tr=scored(panel,p[:,0]>=p[:,1],arm,100,np.max(base,axis=1),days,lock=True)
                rs,ws=expand(d,tr,dict(model="profile",fit="intraday",arm=arm,lat=100,control="same_"+tag))
                rows.extend(rs);weekly.extend(ws)
    pd.DataFrame(rows).to_csv(OUT/"profile_accounts.csv",index=False)
    pd.concat(weekly).to_csv(OUT/"profile_weeks.csv",index=False)
    pd.DataFrame(support).to_csv(OUT/"profile_skill.csv",index=False)
    pd.concat(memory).to_parquet(OUT/"profile_feedback_clock.parquet",index=False)


if __name__=="__main__":
    run()
