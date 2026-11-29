"""A watch is disarmed at the first feed break. Orders already sent retain execution uncertainty."""
import numpy as np
import pandas as pd
from experiments.landmark_regimes.events import week_interval
from experiments.small_take_player.inputs import book
from .build import OUT, all_days
from .paths import NS


def report(f):
    rows=[];rare=[]
    for (period,bank,rule),g in f.groupby(["period","bank","rule"]):
        days=[d for d in all_days() if ("train" if d<"2026-07-01" else "july" if d<"2026-08-01" else "test")==period]
        sent=(g.route_status<0)&g.signal.ge(0)
        cancelled=(g.route_status<0)&g.signal.lt(0)
        daily=pd.DataFrame({"day":g.day,"pnl":g.route_cash,"unknown":sent}).groupby("day").sum().reindex(days,fill_value=0)
        full=daily.loc[daily.unknown==0,"pnl"]
        lo,hi=week_interval(full,full.index)
        cash=g.loc[g.route_status>0,"route_cash"]
        rows.append(dict(period=period,bank=bank,rule=rule,days=len(days),watches=len(g),known_fills=len(cash),
                         cancelled_before_order=cancelled.sum(),orders_unknown=sent.sum(),full_days=len(full),net=full.sum(),
                         daily_lo=lo,daily_hi=hi,without_two_trades=cash.sum()-cash.nlargest(2).sum(),
                         without_two_days=full.sum()-full.nlargest(2).sum()))
        if period=="test" and bank=="clock" and rule=="role":
            for r in g[cancelled|sent].itertuples():
                q=book(r.day)
                times=q.available_ns.to_numpy()
                from .verify import raw_path
                bid=q.bid_nano.to_numpy()//100_000_000
                ask=q.ask_nano.to_numpy()//100_000_000
                valid=q.valid.to_numpy()&(bid>0)&(ask>bid)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
                cut=np.r_[True,(np.diff(times)>15*NS)|(np.diff(q.epoch)!=0)|(valid[1:]!=valid[:-1])]
                raw_result=raw_path(times,bid+ask,np.where(valid,cut.cumsum(),-1),r.now,r.deadline,r.bin,r.side)
                assert raw_result[8]==r.signal
                i=times.searchsorted(r.now,"right")-1
                j=times.searchsorted(r.deadline)
                z=q.iloc[i:j]
                ok=z.valid.to_numpy()&(z.bid_nano.to_numpy()>0)&(z.ask_nano.to_numpy()>z.bid_nano.to_numpy())&(z.bid_size.to_numpy()>0)&(z.ask_size.to_numpy()>0)
                gaps=np.flatnonzero((np.diff(times[i:j])>15*NS)|(~ok[1:])|(np.diff(z.epoch)!=0))
                if len(gaps):
                    k=i+int(gaps[0])+1
                    cause="invalid_or_epoch" if (not ok[k-i] or z.epoch.iat[k-i]!=z.epoch.iat[k-i-1]) else "stale"
                    left,right=times[k-1],times[k]
                    alarm=min(right,left+15*NS) if cause=="stale" else right
                else:
                    cause="end_of_observed_session"
                    left=times[j-1];right=-1;alarm=left+15*NS
                rare.append(dict(day=r.day,clock=r.clock,signal=r.signal,last_quote_ns=left,next_publication_ns=right,
                                 first_alarm_ns=alarm,cause=cause,order_sent=r.signal>=0,deadline=r.deadline))
    return pd.DataFrame(rows),pd.DataFrame(rare)


if __name__=="__main__":
    frame=pd.read_parquet(OUT/"two_level_ledger.parquet")
    values,rare=report(frame)
    values.to_csv(OUT/"feed_accounts.csv",index=False)
    rare.to_csv(OUT/"unknown_watches.csv",index=False)
