"""One-unit GC replay. Entry/exit latency 100 ms, spread in both fills, no extra fee."""
import numpy as np
import pandas as pd

from .resistance import DATA, NS, OUT, read


def replay(path, group):
    cols=["available_ns","bid_nano","ask_nano","seg"]
    q=read(path,"quotes",cols)
    t,bid,ask,seg=(q[col].to_numpy() for col in cols)
    day0=pd.Timestamp(path.name,tz="UTC").value
    breaks=np.r_[True,(np.diff(t)>5*NS)|(seg[1:]!=seg[:-1])|(seg[1:]<0)|(seg[:-1]<0)]
    epoch=breaks.cumsum()
    rows=[]
    for r in group.itertuples():
        clock=day0+r.i*NS
        entry=clock+NS//10
        expiry=entry+60*NS
        j,e,k=np.searchsorted(t,[clock,entry,expiry],side="right")-1
        for sign in (1,-1):
            side=r.side*sign
            rec=dict(day=path.name,phase=r.phase,i=r.i,hot=r.hot,sign=sign,side=side,
                     entry_ns=entry,exit_ns=expiry+NS//10,pnl=np.nan,why="unknown")
            if epoch[e]!=epoch[j] or seg[e]<0 or entry-t[e]>NS:
                rows.append(rec)
                continue
            price=ask[e] if side==1 else bid[e]
            liq=bid if side==1 else ask
            exc=side*(liq[e:k+1]-price)
            hit=np.flatnonzero(np.abs(exc)>=NS)
            if len(hit):
                h=e+hit[0]
                signal=max(t[h],entry)
                why="target" if exc[hit[0]]>0 else "stop"
            else:
                signal=expiry
                why="timer"
            exit_ns=signal+NS//10
            f=t.searchsorted(exit_ns,"right")-1
            if epoch[f]==epoch[e] and exit_ns-t[f]<=NS:
                rec.update(exit_ns=exit_ns,why=why,pnl=side*(liq[f]-price)/NS,
                           entry_px=price/NS,exit_px=liq[f]/NS)
            rows.append(rec)
    return pd.DataFrame(rows)


def account(g,keep):
    free=0
    taken=[]
    for r in g.loc[keep].itertuples():
        clock=pd.Timestamp(r.day,tz="UTC").value+r.i*NS
        if clock>=free:
            free=r.exit_ns
            taken.append(r.Index)
    return g.loc[taken]


def main():
    x=pd.read_parquet(OUT/"events.parquet").query("kind=='poi' and period=='late'")
    paths=pd.concat([replay(DATA/day,g) for day,g in x.groupby("day")],ignore_index=True)
    paths.to_parquet(OUT/"shadow_fills.parquet",index=False)
    rows=[]
    rng=np.random.default_rng(3265)
    for phase in ("contact","accepted"):
        for sign in (1,-1):
            g=paths[(paths.phase==phase)&(paths.sign==sign)].sort_values(["day","i"])
            for sel,keep in [("all",np.ones(len(g),bool)),("hot",g.hot),("ordinary",~g.hot)]:
                trades=account(g,keep)
                known=trades.pnl.dropna()
                byday=trades.groupby("day").pnl.sum()
                controls=np.zeros(1000)
                if sel!="all":
                    for day,part in g.groupby("day"):
                        size=int((part.hot if sel=="hot" else ~part.hot).sum())
                        clocks=pd.Timestamp(day,tz="UTC").value+part.i.to_numpy()*NS
                        exits=part.exit_ns.to_numpy()
                        profits=part.pnl.fillna(0).to_numpy()  # Sum of known payouts, as in selected account.
                        for seed in range(len(controls)):
                            free=0
                            for i in np.sort(rng.choice(len(part),size,replace=False)):
                                if clocks[i]>=free:
                                    controls[seed]+=profits[i]
                                    free=exits[i]
                rows.append(dict(phase=phase,sign=sign,rule=sel,n=len(trades),unknown=trades.pnl.isna().sum(),
                                 net_known=known.sum(),positive_days=int((byday>0).sum()),
                                 without_best_two=known.sum()-known.nlargest(2).sum(),
                                 random_mean_known=controls.mean() if sel!="all" else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"account.csv",index=False)


if __name__=="__main__":
    main()
