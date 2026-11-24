from pathlib import Path
import numpy as np
import pandas as pd
from experiments.range_game_v1 import state
from experiments.range_game_v1.guarded import DEST
from experiments.range_game_v1.run import cohorts
OUT=Path("research_results/range_protection_v1")

def trade(s,r,policy):
    i=r.entry
    d=r.side
    paid=r.entry_price
    stop=d*r.stop
    target=d*(s["lower"][i]+s["upper"][i])/2
    if policy=="near_stop":
        stop=(stop+d*s["signal_close"][i])/2
    if policy=="far_target":
        target=d*(s["upper"][i] if d==1 else s["lower"][i])
    acted=False
    hit=False
    for t in range(i+1,i+10):
        price=s["opens"][t]
        if not np.isfinite(price):
            return np.nan,acted,False
        if t==120 or t-i==9 or not s["valid"][t]:
            break
        mark=d*s["signal_close"][t]
        if mark<=stop or mark>=target:
            hit=acted and mark<=stop
            break
        profit=mark-d*paid-.5
        if profit>=.25*max(.2,.25*(s["upper"][i]-s["lower"][i])):
            if policy=="cash_now":
                acted=True
                break
            if policy=="lock_half":
                new=d*paid+.5+.5*profit
                if new>stop and new<=d*price-.01:
                    stop=new
                    acted=True
    return d*(price-paid)-.5,acted,hit

def run():
    ledger=pd.read_parquet(DEST/"trades.parquet").query("variant=='active' and mode=='hard'")
    index={r.episode_id:r for r in ledger.itertuples()}
    rows=[]
    for year in (2024,2025,2026):
        for s in state.load_year(year):

            # Process only fixed, historically chosen first entries.
            if s["episode_id"] not in index:
                continue
            r=index[s["episode_id"]]
            for policy in ("hard","near_stop","far_target","cash_now","lock_half"):
                net,acted,hit=trade(s,r,policy)
                if policy=="hard":
                    assert np.isclose(net,r.net)
                rows.append(dict(episode_id=r.episode_id,policy=policy,net=net,acted=acted,hit=hit,strong=hit and net>=max(.2,.25*(s["upper"][r.entry]-s["lower"][r.entry])),
                    risk=r.side*(r.entry_price-r.stop),room=r.side*((s["upper"][r.entry]+s["lower"][r.entry])/2-r.entry_price)))
    f=pd.DataFrame(rows)
    f["date"]=pd.to_datetime(f.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    f.to_parquet(OUT/"protection.parquet",index=False)
    sums=[]
    for cohort,days in cohorts(f.date).items():
        for name,g in f[f.date.isin(days)].groupby("policy"):
            sums.append(dict(cohort=cohort,policy=name,n=len(g),unknown=g.net.isna().sum(),net=g.net.sum(),acted=g.acted.sum(),hits=g.hit.sum(),profit_hits=(g.hit & g.net.gt(0)).sum(),strong_hits=g.strong.sum()))
    pd.DataFrame(sums).to_csv(OUT/"protection.csv",index=False)
if __name__=="__main__":
    run()

