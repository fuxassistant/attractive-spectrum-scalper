"""Disentangle risk choice from skipped days and within-day admission in risk memory."""
import numpy as np
import pandas as pd
from numba import njit

from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .evaluate import weeks
from .gc_scale import DEST
from .scaled_eval import data,period


@njit
def simulate(ds,stamps,actions,cash,ends,nd):
    net=np.zeros(nd);old=busy=-1;filled=0
    for i,s in enumerate(actions):
        day=ds[i]
        if day!=old:busy=-1;old=day
        if s<0 or stamps[i]<busy:continue
        filled+=1
        if np.isfinite(cash[i,s]):
            net[day]+=cash[i,s];busy=ends[i,s]
        else:
            net[day]=np.nan;busy=np.iinfo(np.int64).max
    return net,filled


def run():
    root=DEST/"risk_memory"
    dec=pd.read_parquet(root/"decisions.parquet")
    dec=dec[(dec["style"]=="context")&(dec.scale=="prior_median_range")]
    assert len(dec)>0
    f=pd.read_parquet(DEST/"scores.parquet").query("scale=='prior_median_range' and bank=='clock'")
    _,orders,slots=data()
    orders=orders.query("scale=='prior_median_range' and policy_stop!='clock'")
    payout=orders.pivot(index="id",columns="policy_stop",values="pnl")
    end=orders.pivot(index="id",columns="policy_stop",values="end").add_suffix("_end")
    full=dec.merge(f[["id","period","remain"]],on="id",validate="many_to_one").merge(payout.join(end),on="id",validate="many_to_one")
    dates=np.asarray(sorted(slots.day.unique()))
    summary=[]
    for (era,freq),g in full.groupby(["period","frequency"]):
        dt=dates[period(dates)==era]
        p=g.sort_values(["day","signal","id"]).reset_index(drop=True)
        dates_w=pd.to_datetime(dt)
        wk=(dates_w-pd.to_timedelta(dates_w.weekday,unit="D")).strftime("%Y-%m-%d")
        ds=pd.Categorical(p.day,categories=dt).codes.astype(np.int64)
        acts=p.selected.map({"wait":-1,"usd4":0,"units4":1}).to_numpy(np.int64)
        args=(p[["usd4","units4"]].to_numpy(),p[["usd4_end","units4_end"]].to_numpy(np.int64),len(dt))
        realized,n=simulate(ds,p.signal.to_numpy(),acts,*args)
        adm=acts>=0
        simple={}
        for code,name in [(0,"usd4"),(1,"units4")]:
            daily,n_other=simulate(ds,p.signal.to_numpy(),np.where(adm,code,-1),*args)
            both=np.isfinite(realized)&np.isfinite(daily)
            simple["net_"+name+"_same_days"]=daily[both].sum();simple["actual_for_"+name]=realized[both].sum()
            simple["fills_"+name]=n_other;simple["paired_"+name]=both.sum()
        # Date is fixed in the placebo. Reassign WAIT / fixed-dollar / scaled risk while preserving counts within date.
        rng=np.random.default_rng(9716)
        strata=[ix for ix in p.groupby("day").indices.values() if np.unique(acts[ix]).size>1]
        out=[]
        for _ in range(1000):
            other=acts.copy()
            for ix in strata:other[ix]=rng.permutation(acts[ix])
            out.append(simulate(ds,p.signal.to_numpy(),other,*args)[0])
        draws=np.stack(out);common=np.isfinite(realized)&np.isfinite(draws).all(axis=0)
        null=draws[:,common].sum(axis=1)
        summary.append(dict(period=era,frequency=freq,signals=len(p),fills=n,shufflable=sum(map(len,strata)),common_days=common.sum(),
                            actual=realized[common].sum(),random_average=null.mean(),random_p05=np.quantile(null,.05),
                            random_p95=np.quantile(null,.95),share_random_at_least_actual=(null>=realized[common].sum()-1e-8).mean(),
                            **simple))
    assert len(summary)==9
    pd.DataFrame(summary).to_csv(root/"same_admissions_and_shuffle.csv",index=False)


if __name__=="__main__":run()
