import numpy as np
import pandas as pd
from experiments.landmark_regimes.events import week_interval
from .atlas_stats import joined
from .build import OUT, ARMS


def sort_pick(g,cols,ascending):
    return g.sort_values(["now",*cols,"tie","bin"],ascending=[True,*ascending,True,True]).drop_duplicates("now")


def requests(f):
    v=f[f.distance.between(3,10)].copy()
    v["near6"]=(v.distance-6.).abs()
    v["tie"]=(v.bin.astype("int64")*2654435761 + (v.now//10**9)*1103515245) % 2147483647
    total=v.pw_duels+v.cw_duels
    v["strength"]=(2+v.pw_bounces+v.cw_bounces)/(4+total)
    v["informed"]=(total>=2)&(v.strength>=.60)
    offers=[]
    for bank in ("clock","shift"):
        z=v[v[bank+"_n"]>0]
        plain=sort_pick(z,["near6"],[True])
        ranking=["strength",bank+"_days","near6"]
        strong=sort_pick(z,ranking,[False,False,True])
        filt=sort_pick(z[z.informed],ranking,[False,False,True])
        for name,frame in (("base",plain),("strong",strong),("filtered",filt)):
            for arm in ARMS:
                offers.append(frame.assign(policy=bank+"_"+name+"_"+arm,arm=arm))
    z=v[v.clock_n>0]
    cuts=[]
    for name in ("geometry","map"):
        values=z[[name+"_"+a for a in ARMS]].to_numpy()
        candidate=z.assign(arm=np.asarray(ARMS)[values.argmax(axis=1)],edge=values.max(axis=1))
        best=sort_pick(candidate,["edge","near6"],[False,True])
        cut=max(0.,best.loc[best.period.eq("july"),"edge"].quantile(.75))
        cuts.append(dict(model=name,threshold=cut,july_slots=best.period.eq("july").sum()))
        offers.append(best[best.edge>cut].assign(policy="learned_"+name))
    pd.DataFrame(cuts).to_csv(OUT/"cuts.csv",index=False)
    return pd.concat(offers,ignore_index=True)


def ledger(q,mirror=False):
    pieces=[]
    for arm,rows in q.groupby("arm"):
        method=arm+("_mirror" if mirror else "")
        v=rows[["rid","period","week","day","now","clock","next_clock","bin","side","distance","policy","arm"]].copy()
        v["signal"]=rows[arm+"_signal"]
        v["cash"]=rows[method+"_cash"]
        v["status"]=rows[method+"_status"]
        v["end"]=rows[method+"_end"]
        v["trade_side"]=v.side*(-1 if arm=="bounce" else 1)*(-1 if mirror else 1)
        if mirror:
            v["policy"]+="_mirror"
        pieces.append(v)
    return pd.concat(pieces,ignore_index=True).sort_values(["policy","now"])


def evaluate(trades,calendar):
    rec=[];daily=[]
    for name,g in trades.groupby("policy"):
        differences=g.loc[g.status>0,["signal","end"]].sort_values("signal")
        assert (differences.signal.to_numpy()[1:]>=differences.end.to_numpy()[:-1]).all()
        nums=g.assign(unknown=g.status.lt(0),filled=g.status.gt(0),net=g.cash.fillna(0.)).groupby("day").agg(
            requests=("rid","size"),unknown=("unknown","sum"),filled=("filled","sum"),net=("net","sum"))
        ds=calendar.merge(nums,on="day",how="left").fillna(0)
        ds["policy"]=name
        daily.append(ds)
        for period,a in ds.groupby("period"):
            v=g.loc[g.period==period]
            cash=v.loc[v.status>0,"cash"]
            full=a[a.unknown==0]
            low,high=week_interval(full.net,full.day)
            equity=np.r_[0.,cash.cumsum().to_numpy()]
            rec.append(dict(policy=name,period=period,days=len(a),requests=int(a.requests.sum()),
                            trades=len(cash),unknown=int(a.unknown.sum()),net_known=cash.sum(),complete_days=len(full),
                            complete_net=full.net.sum(),week_lo=low,week_hi=high,win=cash.gt(0).mean(),
                            daily_up=(a.net>0).sum(),without_best2=cash.sum()-cash.nlargest(2).sum(),
                            without_two_days=full.net.sum()-full.net.nlargest(2).sum(),
                            closed_drawdown=(np.maximum.accumulate(equity)-equity).max()))
    return pd.DataFrame(rec),pd.concat(daily,ignore_index=True)


def random_control(f, chosen):
    pool={now:g for now,g in f[(f.period=="test")&(f.clock_n>0)&f.distance.between(3,10)].groupby("now")}
    rng=np.random.default_rng(96640)
    records=[]
    policies=["clock_base_magnet","clock_filtered_bounce","clock_filtered_through","learned_geometry","learned_map"]
    for name in policies:
        s=chosen[(chosen.period=="test")&(chosen.policy==name)]
        net=np.zeros(500);unknown=np.zeros(500);filled=np.zeros(500)
        for r in s.itertuples():
            g=pool[r.now]
            opts=g[(g.distance-r.distance).abs()<=1.]
            pick=rng.integers(0,len(opts),size=len(net))
            codes=opts[r.arm+"_status"].to_numpy()[pick]
            net+=np.nan_to_num(opts[r.arm+"_cash"].to_numpy()[pick])
            unknown+=codes<0
            filled+=codes>0
        records.append(dict(policy=name,requests=len(s),net_mean=net.mean(),net_lo=np.quantile(net,.025),
                            net_hi=np.quantile(net,.975),mean_unknown=unknown.mean(),mean_fills=filled.mean()))
    pd.DataFrame(records).to_csv(OUT/"matched_random.csv",index=False)


def main():
    f=joined()
    pred=pd.read_parquet(OUT/"forecasts.parquet")
    f=f.merge(pred[["rid"]+[c for c in pred if c.startswith(("map_","geometry_"))]],on="rid",validate="one_to_one")
    q=requests(f)
    ledger_all=pd.concat([ledger(q),ledger(q,True)],ignore_index=True)
    calendar=f[["day","week","period"]].drop_duplicates()
    scores,daily=evaluate(ledger_all,calendar)
    scores.to_csv(OUT/"accounts.csv",index=False)
    daily.to_csv(OUT/"account_days.csv",index=False)
    ledger_all.to_parquet(OUT/"ledger.parquet",index=False,compression="zstd")
    random_control(f,q)


if __name__=="__main__":
    main()
