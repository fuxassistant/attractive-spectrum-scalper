"""Freeze session actions at each opening with only outcomes then observable."""
import numpy as np
import pandas as pd
from .study import PHASES,OUT,boundaries,book,week_interval


def run():
    f=pd.read_parquet(OUT/"known_states.parquet")
    calendar=pd.read_csv(OUT/"sessions.csv")
    asia=pd.read_csv(OUT/"asia_shadow_daily.csv").set_index(["day","stage"])
    rows=[]
    for stage,g in f.groupby("stage"):
        g=g.sort_values(["ns","id"]).reset_index(drop=True)
        p1=np.full(len(g),np.nan); p2=p1.copy()
        for day,d in g.groupby("day"):
            clock=boundaries(day)
            for k,phase in enumerate(PHASES[1:],1):
                ids=d.index[d.phase==phase]
                if k==1:
                    if (day,stage) not in asia.index: continue
                    rec=asia.loc[(day,stage)]
                    if rec.n>=2: p1[ids],p2[ids]=rec.asia_fade,rec.asia_push
                else:
                    prior=d[(d.ns>=clock[k-1])&(d.fade_end>=0)&(d.push_end>=0)&
                            (d.fade_end<clock[k])&(d.push_end<clock[k])][["fade","push"]].dropna()
                    if len(prior)>=2:
                        p1[ids],p2[ids]=prior.fade.mean(),prior.push.mean()
        for source,(a,b) in {"previous_phase":(p1,p2),"yesterday":(g.yday_fade,g.yday_push)}.items():
            known=np.isfinite(a)&np.isfinite(b)
            preferred=np.where(a>b,"fade","push"); other=np.where(a>b,"push","fade")
            for mode,act in {"same":preferred,"inverse":other,"positive_only":np.where(np.maximum(a,b)>0,preferred,"wait"),
                             "push_after_losing_fade":np.where(a<0,"push","fade")}.items():
                act=np.where(known,act,"wait")
                for split,part in g.groupby("split"):
                    dates=calendar.loc[calendar.split==split,"day"]
                    led=book(part,act[part.index])
                    day=led.groupby("day").pnl.agg(["sum","size","count"]).reindex(dates,fill_value=0)
                    net=day["sum"].where(day["size"]==day["count"])
                    lo,hi,_=week_interval(net)
                    rows.append(dict(stage=stage,source=source,mode=mode,split=split,opened=len(led),
                        complete=net.count(),known_cash=net.sum(),full_net=net.sum(min_count=len(dates)),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"session_rotation.csv",index=False)


if __name__=="__main__":
    run()
