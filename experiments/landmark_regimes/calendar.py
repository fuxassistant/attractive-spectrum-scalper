import numpy as np
import pandas as pd

from experiments.brick_risk_player.calendar_review import NYSE, open_ref
from experiments.brick_risk_player.levels import REGULAR, DATED, schedule
from experiments.brick_risk_player.paths import NS

MIN=60*NS
REGULAR_NAMES=[n for n,_,_ in REGULAR if n!="GC_settle_end"]
MACRO=[n for n,_,_ in DATED]
NAMES=REGULAR_NAMES+MACRO
OFFSETS=tuple(range(-30,31,5))
CONTROL=(-30,-25,-20,20,25,30)
GROUP={n:("asia" if n.startswith("SGE") or n=="Tokyo" else "open" if n in ("London","NYSE","COMEX_legacy")
          else "news" if n in MACRO else "fix") for n in NAMES}


def active_clocks(day):
    clocks=[]
    for stamp,bundle in schedule(day):
        names=tuple(n for n in bundle.split("+") if n!="GC_settle_end" and open_ref(n,day)
                    and not (n=="GC_settle_open" and day[5:] in NYSE))
        if names:clocks.append((int(stamp),names))
    return clocks


def phases(times,clocks,name):
    before=np.zeros(len(times),bool);after=before.copy()
    for t,names in clocks:
        if name in names:
            before|=(times>=t-15*MIN)&(times<t)
            after|=(times>=t)&(times<t+15*MIN)
    return before,after


def session(times,day):
    ts=lambda hm,tz:pd.Timestamp(day+" "+hm,tz=tz).value
    return np.select([times<ts("08:00","Europe/London"),times<ts("08:20","America/New_York"),
                      times<ts("16:00","Europe/London"),times<ts("16:00","America/New_York")],
                     ["Asia","Europe","Europe_US","US"],default="late")
