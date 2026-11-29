"""Compare a return to the POI with an equally distant band straight ahead."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS, index_at
from .events import OUT
from .model import block_ci


@njit(cache=True,nogil=True)
def hits(raw,t,mid,seg,stamp,deadline,center):
    i=index_at(raw,t,seg,stamp)
    if i<0:
        return -2,-2
    mirror = 2*mid[i]-center
    side = 1 if mid[i]>center else -1
    original = ahead = -1
    end = np.searchsorted(t,deadline,"left")
    for j in range(i,end):
        if seg[j]!=seg[i]:
            break
        for which in (0,1):
            if (which==0 and original!=-1) or (which==1 and ahead!=-1):
                continue
            gap=(mid[j]-center)*side if which==0 else (mirror-mid[j])*side
            if gap <= .5+1e-8:
                hit = t[j] if gap>=-.5-1e-8 else -3
                if which==0:
                    original=hit
                else:
                    ahead=hit
        if original!=-1 and ahead!=-1:
            break
    last=index_at(raw,t,seg,deadline-1)
    if last<0 or seg[last]!=seg[i]:
        original = -2 if original==-1 else original
        ahead = -2 if ahead==-1 else ahead
    return original,ahead


def day_rows(group):
    raw,t,b,a,seg=tape(group.day.iloc[0])
    mid=(b+a)/20.
    result=[]
    for r in group.itertuples():
        for name,deadline in (("clock",r.deadline_ns),("10min",r.stamp+600*NS)):
            if deadline>r.deadline_ns:
                continue
            original,ahead=hits(raw,t,mid,seg,r.stamp,deadline,r.center)
            result.append(dict(event_id=r.event_id,day=r.day,split=r.split,bank=r.bank,kind=r.kind,
                               radius=r.radius,horizon=name,original=original,ahead=ahead))
    return result


def run():
    routes=pd.read_parquet(OUT/"distances.parquet").merge(pd.read_parquet(OUT/"events.parquet",
        columns=["event_id","center","deadline_ns"]),validate="many_to_one")
    with ThreadPoolExecutor(2) as pool:
        f=pd.DataFrame([row for chunk in pool.map(day_rows,(g for _,g in routes.groupby("day"))) for row in chunk])
    f.to_parquet(OUT/"mirror_paths.parquet",index=False)
    summarize(f)


def summarize(f):
    out=[]
    for (split,bank,radius,horizon),g in f.groupby(["split","bank","radius","horizon"]):
        known=g[(g.original>=-1) & (g.ahead>=-1)]
        resolved=known[(known.original>=0)|(known.ahead>=0)]
        first=(resolved.original>=0)&((resolved.ahead<0)|(resolved.original<resolved.ahead))
        lo,hi=block_ci(resolved.day,first.astype(float)) if len(resolved) else (np.nan,np.nan)
        out.append(dict(split=split,bank=bank,radius=radius,horizon=horizon,started=len(g),known=len(known),
            returned=(known.original>=0).mean(),forward=(known.ahead>=0).mean(),first_resolved=len(resolved),
            first_toward=first.mean(),first_low=lo,first_high=hi))
    pd.DataFrame(out).to_csv(OUT/"mirror_rates.csv",index=False)


if __name__=="__main__":
    run()
