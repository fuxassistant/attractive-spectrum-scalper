"""Reconstruct the stages of a fresh wall test after every initial stop in the 15-minute organizer."""
import json

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE, NS
from .series import BASE, OUT, Market, reserved, retest


def state(distance):
    k, sign = retest(distance)
    if k >= 0:
        return ("reclaim" if sign==1 else "accept_outside"), int(k)
    far = np.flatnonzero(np.abs(distance)>=.5-1.e-8)
    if not len(far):
        return "no_departure",-1
    touches = np.flatnonzero(np.abs(distance[far[0]+1:])<=.25+1.e-8)
    return ("retested_no_confirmation" if len(touches) else "departed_no_retest"), -1


def main():
    fills=pd.read_parquet(BASE/"fills.parquet",filters=[("latency_ms","==",100)])
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    activity=[]
    for date,rows in fills.groupby("date"):
        market=Market(sources[date])
        for r in reserved(rows):
            if r.reason!="stop":
                continue
            risk=max(.3,r.width*.5)
            deadline=r.visit_ns+900*NS
            ends=min(r.exit_ns+120*NS,deadline)
            a,b=market.seconds.searchsorted([r.exit_ns,min(ends,r.support_end_ns)],side="right")
            cut=market.seconds[a:b]
            z=(market.mid[a:b]-r.paid)*r.side/risk
            invalid=np.flatnonzero((market.seg[a:b]!=r.seg)|~np.isfinite(z))
            if len(invalid):
                cut,z=cut[:invalid[0]],z[:invalid[0]]
            name,k=state(z)
            record=dict(date=date,split=r.split,episode_id=r.episode_id,state=name,initial_loss=r.pnl,
                        risk=risk,cut_ns=-1,delay_s=np.nan,same=np.nan,flip=np.nan)
            if k<0 and (r.support_end_ns<ends or len(invalid)):
                record["state"]="unknown"
            if k>=0:
                when=int(cut[k])
                record.update(cut_ns=when,delay_s=(when-r.exit_ns)/NS)
                for col,di in (("same",r.side),("flip",-r.side)):
                    _,_,cash,_,_=market.leg(r,when,di,1,risk,deadline)
                    record[col]=cash
            activity.append(record)
    data=pd.DataFrame(activity)
    data.to_parquet(OUT/"series_activity.parquet",index=False)
    out=[]
    for (split,name),rows in data.groupby(["split","state"]):
        known=rows.dropna(subset=["same","flip"])
        out.append(dict(split=split,state=name,n=len(rows),days=rows.date.nunique(),
            paired_legs=len(known),median_delay_s=rows.delay_s.median() if rows.delay_s.notna().any() else np.nan,
            same=known.same.mean(),flip=known.flip.mean(),best_hindsight=np.maximum(known.same,known.flip).mean(),
            both_loss=((known.same<=0)&(known.flip<=0)).sum()))
    pd.DataFrame(out).to_csv(OUT/"series_activity.csv",index=False)


if __name__=="__main__":
    main()
