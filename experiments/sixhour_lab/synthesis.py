"""Paired weekly uncertainty, cal-only policy choice and portable result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from .weekly import OUT,weeks


def pairs(frame,model,base,split):
    d=frame[[model,base]]
    w=weeks(d).dropna()
    if len(w)<2:return {}
    vals=w.to_numpy()
    rng=np.random.default_rng(240917)
    adjacent=np.flatnonzero((w.index[1:]-w.index[:-1])==pd.Timedelta(weeks=1))
    if not len(adjacent):return {}
    # Resample complete adjacent week pairs, retaining pairing across policies.
    k=(len(vals)+1)//2
    idx=rng.choice(adjacent,size=(5000,k))
    idx=np.stack([idx,idx+1],axis=2).reshape(5000,-1)[:,:len(vals)]
    b=vals[idx]
    diff=b[:,:,0]-b[:,:,1]
    gain=vals[:,0]-vals[:,1]
    median_delta=np.median(b[:,:,0],axis=1)-np.median(b[:,:,1],axis=1)
    return dict(policy=model,base=base,split=split,pair_weeks=len(vals),positive_weeks=(vals[:,0]>0).sum(),
        improved_weeks=(gain>0).sum(),week_med=np.median(vals[:,0]),base_med=np.median(vals[:,1]),
        median_gain=np.median(gain),gain_lo=np.quantile(np.median(diff,axis=1),.025),
        gain_hi=np.quantile(np.median(diff,axis=1),.975),median_diff=np.median(vals[:,0])-np.median(vals[:,1]),
        diff_lo=np.quantile(median_delta,.025),diff_hi=np.quantile(median_delta,.975),
        med_lo=np.quantile(np.median(b[:,:,0],axis=1),.025),med_hi=np.quantile(np.median(b[:,:,0],axis=1),.975),
        best_week=max(vals[:,0]),without_best=vals[:,0].sum()-max(vals[:,0]))


def choice(target):
    paths=sorted((OUT/"models").glob("*_scores.csv"))
    table=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    records=[]
    for bank in ("volume","dwell","prior_close"):
        f=table[table.policy.str.startswith(bank+"_")&table.policy.str.endswith("_positive")]
        f=f[~f.policy.str.contains("_back_positive")]
        for cut in (.25,.5,.75):
            cal=f[(f.split=="cal")&(f.activity2>=cut*f.days)&(f.observed_weeks>=.75*f.weeks)]
            if cal.empty:continue
            picked=cal.sort_values(["week_median","worst_week","policy"],ascending=[False,False,True]).iloc[0]
            later=f[(f.policy==picked.policy)&(f.split=="test")].iloc[0]
            records.append(dict(bank=bank,activity_min=cut,candidates=len(cal),selected=picked.policy,
                passes_wait=picked.week_median>0,cal_median=picked.week_median,cal_two_days=picked.activity2,
                test_median=later.week_median,test_two_days=later.activity2,test_n=later.orders,
                test_worst=later.worst_week,test_settled=later.settled,test_weeks=later.observed_weeks))
    pd.DataFrame(records).to_csv(target/"profile_cal_only_selection.csv",index=False)
    table.to_csv(target/"profile_panel.csv",index=False)


def run():
    target=OUT/"summary"
    target.mkdir(exist_ok=True)
    cash=pd.read_csv(OUT/"daily.csv",index_col="day",parse_dates=True)
    which=["q0.25_capinf","q0.25_cap4","q0.75_cap4","weekly_4_median","daily_4_median",
        "weekly_12_median","daily_12_median"]
    out=[]
    for split,a,b in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01")):
        z=cash.loc[a:b]
        for s in which:
            for ref in ("WAIT","q0.25_capinf","q0.25_cap4"):
                if ref!=s:out.append(pairs(z,s,ref,split))
    if (OUT/"budget_daily.csv").exists():
        budget=pd.read_csv(OUT/"budget_daily.csv",parse_dates=["day"]).pivot(index="day",columns="policy",values="net")
        for split,a,b in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-30")):
            for s in ("median_opening","q75_opening","median_peak","q75_peak"):
                out.append(pairs(budget.loc[a:b],s,"clock",split))
    pd.DataFrame([r for r in out if r]).to_csv(target/"paired_weekly.csv",index=False)
    choice(target)


if __name__=="__main__":run()
