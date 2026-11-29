"""Test whether adverse return feedback plus a persistent price trend selects profitable pushes."""
import numpy as np
import pandas as pd
from .study import PHASES,OUT,book,week_interval


def signal(f):
    last_eff=np.select([f.phase.eq(p) for p in PHASES[1:]],
        [f[p+"_eff"] for p in PHASES[:-1]],default=np.nan)
    with_trend=(np.abs(last_eff)>=.5)&(last_eff*f.move30>0)&(last_eff*f.side>0)
    return with_trend


def run():
    f=pd.read_parquet(OUT/"known_states.parquet")
    dates=pd.read_csv(OUT/"sessions.csv")
    results=[]
    for (stage,split),g in f.groupby(["stage","split"]):
        trend=signal(g)
        groups={"two_losses":g.loss2,"trend_confirmed":trend,"both":trend&g.loss2,
                "trend_no_recent_losses":trend&~g.loss2}
        for group,flag in groups.items():
            part=g[flag]
            for arm in ["fade","push","push4","fade4"]+(["delay","wide","add"] if stage=="leave" else []):
                led=book(part,np.full(len(part),arm,dtype=object))
                daily=led.groupby("day").pnl.agg(["sum","size","count"]).reindex(dates.loc[dates.split==split,"day"],fill_value=0)
                net=daily["sum"].where(daily["count"]==daily["size"])
                lo,hi,_=week_interval(net)
                results.append(dict(stage=stage,split=split,group=group,arm=arm,signals=len(part),
                      opened=len(led),complete=net.count(),net=net.sum(min_count=len(net)),known_day_sum=net.sum(),
                      lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(OUT/"aligned_trend.csv",index=False)


if __name__=="__main__":
    run()
