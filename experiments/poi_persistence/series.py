"""Three-attempt, same-wall campaigns on a shared, time-reserved organizer."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, quotes
from experiments.poi_selfcrit_90.scores import day_interval

OUT = CACHE.parents[1]/"poi_persistence"
BASE = OUT.parent/"poi_range_ssl"
ARMS = {
    "once": ("stop",False),
    "instant_flat": ("instant",False), "instant_double": ("instant",True),
    "retest_same": ("same",False), "retest_opposite": ("opposite",False),
    "retest_semantic": ("semantic",False), "retest_semantic_double": ("semantic",True),
    "retest_inverted": ("inverted",False), "retest_coin": ("coin",False),
}


@njit(cache=True)
def retest(distance):
    """Oriented distance from the old wall in initial risk units; restart after every stop."""
    stage, count, old = 0, 0, 0
    for k, z in enumerate(distance):
        if not np.isfinite(z):
            break
        if stage == 0:
            if abs(z) >= .5-1.e-8:
                stage = 1
        elif stage == 1:
            if abs(z) <= .25+1.e-8:
                stage = 2
        else:
            sign = 1 if z >= .25-1.e-8 else (-1 if z <= -.25+1.e-8 else 0)
            count = count+1 if sign and sign==old else int(sign!=0)
            old = sign
            if count==3:
                return k, sign
    return -1, 0


def size_allowed(cash, risk, wanted):
    return max(0,min(wanted,math.floor(7+min(0.,cash)/risk+1.e-8)))


class Market:
    def __init__(self, src):
        self.t, bid, ask, _, _ = quotes(src)
        self.bid, self.ask = bid/NS, ask/NS
        f = pq.read_table(ROOT/"market"/src["key"]/"quotes.parquet",columns=["available_ns","bid_size","ask_size"])
        times=f["available_ns"].to_numpy()
        last=np.r_[np.flatnonzero(np.diff(times)),len(times)-1]
        np.testing.assert_array_equal(times[last],self.t)
        self.bid_size,self.ask_size=(f[k].to_numpy()[last] for k in ("bid_size","ask_size"))
        s=pd.read_parquet(CACHE/src["date"]/"seconds.parquet",columns=["t","bid","ask","seg"])
        self.seconds=s.t.to_numpy()
        self.mid=(s.bid.to_numpy()+s.ask.to_numpy())*.5
        self.seg=s.seg.to_numpy()

    def opportunity(self,r,previous,deadline,mode,risk):
        if mode=="instant":
            return previous,1,"direct"
        end=min(previous+120*NS,deadline)
        a=self.seconds.searchsorted(previous,"right")
        b=self.seconds.searchsorted(min(end,r.support_end_ns),"right")
        z=(self.mid[a:b]-r.paid)*r.side/risk
        bad=np.flatnonzero(self.seg[a:b]!=r.seg)
        if len(bad):
            z=z[:bad[0]]
        k,sign=retest(z)
        if k>=0:
            return int(self.seconds[a+k]),sign,"signal"
        return end,0,"unknown" if end>r.support_end_ns or len(bad) else "no_retest"

    def leg(self,r,decision,side,size,risk,deadline):
        latency=r.latency_ms*1_000_000
        end_support=self.t.searchsorted(r.support_end_ns,"right")
        i=self.t.searchsorted(decision+latency)
        if decision+latency>=deadline:
            return "deadline",decision,0.,np.nan,-1
        if i>=end_support or self.t[i]-decision>NS:
            return "unknown",decision,np.nan,np.nan,-1
        opened=self.t[i]
        if opened>=deadline:
            return "deadline",deadline,0.,np.nan,-1
        if (self.ask_size if side==1 else self.bid_size)[i]<size:
            return "depth_veto",opened,0.,np.nan,-1
        paid=(self.ask if side==1 else self.bid)[i]
        marks=self.bid if side==1 else self.ask
        due=min(deadline,opened+120*NS)
        right=min(self.t.searchsorted(due),end_support)
        change=(marks[i:right]-paid)*side
        hit=np.flatnonzero((change<=-risk+1.e-8)|(change>=2*risk-1.e-8))
        reason="timer"
        if len(hit):
            j=hit[0]
            trigger=self.t[i+j]
            if trigger+latency<due:
                due=trigger+latency
                reason="stop" if change[j]<0 else "target"
        k=self.t.searchsorted(due)
        if k>=end_support or self.t[k]-due>NS or (self.bid_size if side==1 else self.ask_size)[k]<size:
            return "unknown",int(opened),np.nan,paid,int(opened)
        return reason,int(self.t[k]),(marks[k]-paid)*side*size,paid,int(opened)


def reserved(rows):
    until=-1
    for r in rows.sort_values("visit_ns").itertuples(index=False):
        if r.eligible and r.visit_ns>until:
            yield r
            until=r.visit_ns+900*NS


def replay(r,book,arm):
    mode,double=ARMS[arm]
    risk=max(.30,.50*r.width)
    deadline=r.visit_ns+900*NS
    cash,previous,reason=r.pnl,r.exit_ns,r.reason
    qty=1 if r.fill_ns>=0 else 0
    traded=int(qty>0)
    attempts=[]
    if mode!="stop":
        for order in (2,3):
            if reason!="stop" or previous>=deadline:
                break
            n=size_allowed(cash,risk,2**(order-1) if double else 1)
            if not n:
                reason="budget_veto"
                break
            cut,sign,activity=book.opportunity(r,previous,deadline,mode,risk)
            if not sign:
                reason=activity
                if reason=="unknown":
                    cash=np.nan
                break
            if mode=="coin":
                raw=hashlib.sha256(f"{r.episode_id}/{order}".encode()).digest()
                direction=1 if raw[0]%2 else -1
            elif mode in ("instant","same"):
                direction=1
            elif mode=="opposite":
                direction=-1
            else:
                direction=sign if mode=="semantic" else -sign
            side=direction*r.side
            reason,previous,pnl,price,opened=book.leg(r,cut,side,n,risk,deadline)
            attempts.append(dict(attempt=order,signal_ns=cut,signal=sign,side=side,size=n,fill_ns=opened,
                                 fill_price=price,out_ns=previous,outcome=reason,increment=pnl,start_cash=cash))
            if opened>=0:
                qty+=n
                traded+=1
            cash+=pnl
    return dict(cash=cash,increment=cash-r.pnl,close_reason=reason,contracts=qty,attempts=traded,
                budget=7*risk,first_cash=r.pnl),attempts


def describe(paths):
    stats=[]; paired=[]
    for (phase,lat),base in paths.groupby(["split","latency_ms"]):
        for arm,g in base.groupby("arm"):
            bad_dates=set(g.loc[g.cash.isna(),"date"])
            q=g[~g.date.isin(bad_dates)].sort_values("visit_ns")
            book=q.cash.cumsum().to_numpy()
            drawdown=np.max(np.maximum.accumulate(np.r_[0.,book])[1:]-book) if len(q) else np.nan
            stops=q[q.first_reason.eq("stop")]
            stats.append(dict(split=phase,latency_ms=lat,arm=arm,all_origins=len(g),unknown=g.cash.isna().sum(),
                    clean_days=q.date.nunique(),n=len(q),cash=q.cash.sum(),closed_dd=drawdown,
                    worst=q.cash.min(),p05=q.cash.quantile(.05),stop_origins=len(stops),
                    recovered=(stops.cash>0).sum(),second=(q.attempts>=2).sum(),third=(q.attempts>=3).sum(),
                    contracts=q.contracts.sum(),over_budget=(q.cash < -q.budget-1e-8).sum()))
            for ctrl in ("once","instant_flat","retest_same","retest_inverted","retest_semantic"):
                reference=base[base.arm.eq(ctrl)]
                pair=g.merge(reference[["episode_id","cash"]],on="episode_id",suffixes=("","_ctrl"),validate="one_to_one")
                pair=pair[~pair.date.isin(pair.loc[pair[["cash","cash_ctrl"]].isna().any(axis=1),"date"])]
                diff=pair.cash-pair.cash_ctrl
                ci=day_interval(diff,pair.date)
                paired.append(dict(split=phase,latency_ms=lat,arm=arm,control=ctrl,days=pair.date.nunique(),
                    n=len(pair),delta=diff.sum(),mean=diff.mean(),lo=ci[0],hi=ci[1]))
    pd.DataFrame(stats).to_csv(OUT/"series_accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"series_pairs.csv",index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fills=pd.read_parquet(BASE/"fills.parquet")
    sources={x["date"]:x for x in json.loads((CACHE.parent/"sources.json").read_text())}
    records=[]; attempts=[]
    for date,all_rows in fills.groupby("date"):
        market=Market(sources[date])
        for latency,group in all_rows.groupby("latency_ms"):
            for r in reserved(group):
                meta=dict(date=date,split=r.split,latency_ms=latency,episode_id=r.episode_id,
                          visit_ns=r.visit_ns,first_reason=r.reason)
                for arm in ARMS:
                    summary,legs=replay(r,market,arm)
                    records.append(dict(meta,arm=arm,**summary))
                    attempts.extend(dict(meta,arm=arm,**leg) for leg in legs)
    paths=pd.DataFrame(records)
    paths.to_parquet(OUT/"series_paths.parquet",index=False)
    pd.DataFrame(attempts).to_parquet(OUT/"series_attempts.parquet",index=False)
    describe(paths)


if __name__=="__main__":
    main()
