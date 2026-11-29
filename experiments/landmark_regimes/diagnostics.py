import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.gap_audit import alternative_account
from experiments.brick_risk_player.paths import LAT,NS
from experiments.small_take_player.inputs import book
from .policy import MODES,joined
from .native import OUT
from .events import week_interval


def score_intervals(forecasts):
    labels=joined()[["day","bank","id","relative","activity8","success8"]]
    f=forecasts.merge(labels,on=["day","bank","id","relative"],validate="one_to_one")
    f=f[~f.part.isin(["fit","july"])&f.eligible].copy()
    f["week"]=pd.to_datetime(f.day).dt.to_period("W-SUN").astype(str)
    records=[]
    for target,prefix in (("activity8","a_"),("success8","p_")):
        v=f.dropna(subset=target)
        if target=="activity8":v=v[v.relative.eq(1)]
        groups=[g for _,g in v.groupby("week")]
        rng=np.random.default_rng(88019)
        W=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2500)
        n=np.array([len(g) for g in groups])
        pos=np.array([g[target].sum() for g in groups]);neg=n-pos
        def boot(name):
            pairs=np.zeros((len(groups),len(groups)))
            scores=[(g.loc[g[target]==1,prefix+name].to_numpy(),np.sort(g.loc[g[target]==0,prefix+name])) for g in groups]
            for i,(high,_) in enumerate(scores):
                for j,(_,low) in enumerate(scores):
                    pairs[i,j]=(low.searchsorted(high,"left").sum()+low.searchsorted(high,"right").sum())/2
            num=np.einsum("ri,ij,rj->r",W,pairs,W)
            auc=num/((W@pos)*(W@neg))
            error=np.array([np.sum((g[prefix+name]-g[target])**2) for g in groups])
            return auc,(W@error)/(W@n)
        ref=boot("state")
        for name in MODES:
            alt=boot(name)
            for measure,a,b in zip(("auc","brier"),alt,ref):
                diff=a-b
                lo,hi=np.quantile(diff,[.025,.975])
                records.append(dict(target=target,model=name,measure=measure,weeks=len(groups),mean_boot=diff.mean(),
                                    delta_week_lo=lo,delta_week_hi=hi))
    pd.DataFrame(records).to_csv(OUT/"incremental_scores.csv",index=False)


def sensitivity(f):
    daily=pd.read_csv(OUT/"account_days.csv")
    base=daily[daily.model.isin(MODES)].copy()
    base["n30"]=base.n;base["unknown30"]=base.unknown;base["net30"]=base.net
    holes=[]
    for day,rows in base[base.unknown>0].groupby("day"):
        quotes=book(day)
        dayf=f[f.day.eq(day)].assign(entry_ns=lambda a:a.signal_ns+LAT)
        for i,r in rows.iterrows():
            requests=dayf[dayf["request_"+r.model]]
            a=alternative_account(day,quotes,requests)
            base.loc[i,["n30","unknown30","net30"]]=[a["n"],a["unknown"],a["net_known"]]
        led=pd.read_parquet(OUT/"ledger.parquet")
        bad=led[led.day.eq(day)&led.model.isin(MODES)&led.cash.isna()]
        qt=quotes.available_ns.to_numpy()
        bid=quotes.bid_nano.to_numpy();ask=quotes.ask_nano.to_numpy();ep=quotes.epoch.to_numpy()
        valid=quotes.valid.to_numpy()&(bid>0)&(ask>bid)&quotes.bid_size.gt(0).to_numpy()&quotes.ask_size.gt(0).to_numpy()
        for r in bad.drop_duplicates(["id","bank","side"]).itertuples():
            i=qt.searchsorted(r.signal_ns,"right")-1;j=qt.searchsorted(r.signal_ns+90*60*NS,"right")
            broken=np.flatnonzero((np.diff(qt[i:j])>15*NS)|(~valid[i+1:j])|(ep[i+1:j]!=ep[i:j-1]))
            if len(broken):
                k=i+1+broken[0]
                holes.append(dict(day=day,id=r.id,side=r.side,at_ns=int(qt[k]),previous_ns=int(qt[k-1]),
                                  gap_seconds=(qt[k]-qt[k-1])/NS,valid=bool(valid[k]),epoch_change=bool(ep[k]!=ep[k-1])))
            else:
                holes.append(dict(day=day,id=r.id,side=r.side,source_end_ns=int(qt[-1])))
    base.to_csv(OUT/"replay_age_sensitivity.csv",index=False)
    (OUT/"source_gaps.json").write_text(json.dumps(holes,indent=2),encoding="utf8")


def exact_count():
    actual=pd.read_csv(OUT/"account_days.csv").query("model=='combo_memory'")[["day","n","net"]]
    rnd=pd.read_parquet(OUT/"random_days.parquet").merge(actual,on=["day","n"],suffixes=("","_actual"))
    rows=[];rng=np.random.default_rng(55711)
    for part,g in [*rnd.groupby("part"),("test",rnd)]:
        samples=[];truth=0.; sizes=[]
        for _,v in g.groupby("day"):
            z=v[["net","unknown"]].to_numpy()
            samples.append(z[rng.integers(0,len(z),2000)])
            truth+=v.net_actual.iat[0];sizes.append(len(z))
        totals=sum(samples);lo,hi=np.quantile(totals[:,0],[.025,.975])
        rows.append(dict(part=part,matched_days=len(samples),min_donors=min(sizes),model_known=truth,mean=totals[:,0].mean(),
                         low=lo,high=hi,unknown_mean=totals[:,1].mean()))
    pd.DataFrame(rows).to_csv(OUT/"exact_random.csv",index=False)


def fixed_requests():
    daily = pd.read_csv(OUT / "account_days.csv")
    baseline = daily.loc[daily.model.eq("state")].set_index("day")
    rows = []
    for name, account in daily[daily.model.str.endswith("_on_state")].groupby("model"):
        alt = account.set_index("day").reindex(baseline.index)
        complete = baseline.unknown.eq(0) & alt.unknown.eq(0)
        delta = (alt.net - baseline.net).loc[complete]
        low, high = week_interval(delta, delta.index)
        rows.append(dict(model=name, complete_days=len(delta), up=(delta > 0).sum(), down=(delta < 0).sum(),
                         delta_sum=delta.sum(), delta_without_best2=delta.sum() - delta.nlargest(2).sum(),
                         daily_delta_week_lo=low, daily_delta_week_hi=high))
    pd.DataFrame(rows).to_csv(OUT / "fixed_requests.csv", index=False)


if __name__=="__main__":
    f=pd.read_parquet(OUT/"forecasts.parquet")
    score_intervals(f);sensitivity(f);exact_count();fixed_requests()
