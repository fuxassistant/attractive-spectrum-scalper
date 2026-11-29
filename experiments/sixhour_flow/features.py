"""Trade effort, effective motion and spread behaviour at known POI decisions."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE,TAPE
from experiments.poi_reversal_cost.build import OUT as RETURN_DATA,PARENT

NS=10**9
BASE_OUT=Path("research_results/sixhour_flow")
OUT=BASE_OUT/"canonical" if os.environ.get("GC_FLOW_CANONICAL")=="1" else BASE_OUT
LATE=Path("research_results/poi_stall_transfer")
FORWARD=Path("research_results/sixhour_forward")
MEASURES=("volume","n_prints","net","travel","eff","range","flips","pace","spread",
          "spread_churn","spread_jump","impact","zone_share","zone_effort","flow","pressure")


def trades_source(day):
    if day>"2026-09-01" or (day=="2026-07-03" and OUT!=BASE_OUT):
        signed=FORWARD/"inputs"/"prints"/(day+".parquet")
        if not signed.exists():
            raise FileNotFoundError(f"Missing signed, reconciled trade archive: {signed}")
        return signed
    return TAPE/(day+".parquet")


def market_folder(day):
    from experiments.small_take_player.inputs import folder
    return BASE_OUT/"july03"/"map"/day if day=="2026-07-03" and OUT!=BASE_OUT else folder(day)


def window(t,mid,spread,segments,st,px,qty,ag,now,seconds,side,zone):
    """Quotes are one-second as-of snapshots. Trades use (left, right] receive time."""
    l=t.searchsorted(now-seconds*NS,"right")-1
    r=t.searchsorted(now,"right")-1
    if l<0 or r<=l or segments[r]<0 or segments[l]!=segments[r] or now-t[r]>=NS:
        return dict.fromkeys(MEASURES,np.nan)
    a,b=st.searchsorted([now-seconds*NS,now],"right")
    v,p,d=qty[a:b],px[a:b],ag[a:b]
    m=mid[l:r+1]; s=spread[l:r+1]
    steps=np.diff(m)
    n=steps[steps!=0]
    path=np.abs(steps).sum()
    net=side*(m[-1]-m[0])
    vol=v.sum()
    match=np.abs(p-zone)<=.5
    zvol=v[match].sum()
    signed=(np.sum(v*d)*side if len(v) else np.nan)
    return dict(volume=vol,n_prints=len(v),net=net,travel=path,eff=net/max(.1,path),
                range=np.ptp(m),flips=np.count_nonzero(n[:-1]*n[1:]<0),pace=len(n)/seconds,
                spread=s.mean(),spread_churn=np.mean(np.abs(np.diff(s))>1e-8),
                spread_jump=s[-1]-np.median(s),
                impact=net/np.sqrt(max(1.,vol)),zone_share=zvol/max(1.,vol),
                zone_effort=zvol/max(.1,np.ptp(m)),flow=signed/max(1.,vol),
                pressure=side*(m[-1]-np.average(p,weights=v)) if vol else np.nan)


def per_day(g,directory=None,source=None):
    day=g.date.iat[0]
    extra=day>"2026-09-01"
    directory=(LATE/"map" if extra else CACHE)/day if directory is None else directory
    source=trades_source(day) if source is None else source
    if not (directory/"seconds.parquet").exists() or not source.exists():
        return [dict(uid=r.uid) for r in g.itertuples()]
    s=pd.read_parquet(directory/"seconds.parquet",columns=["t","bid","ask","seg"])
    args=(s.t.to_numpy(),(s.bid+s.ask).to_numpy()/2,(s.ask-s.bid).to_numpy(),s.seg.to_numpy())
    tr=pd.read_parquet(source)
    if not tr.ts_recv.is_monotonic_increasing: raise ValueError("Out-of-order received trades")
    ag=tr.side.map({65:-1.,66:1.,78:0.}).fillna(0.).to_numpy() if "side" in tr else np.full(len(tr),np.nan)
    tape=tr.ts_recv.to_numpy(),tr.price.to_numpy(),tr["size"].to_numpy(),ag
    bricks=pd.read_parquet(directory/"bricks.parquet")
    clocks={sc:g for sc,g in bricks.groupby("sc") if sc in (50,100,200)}
    rows=[]
    for r in g.itertuples():
        now=int(r.decision_ns)
        out=dict(uid=r.uid)
        for w in (30,120,600):
            snap=window(*args,*tape,now,w,r.side,r.zone)
            out.update({f"f{w}_{k}":v for k,v in snap.items()})
            if np.isnan(snap["volume"]): continue
            for sc,z in clocks.items():
                a,b=z.t.searchsorted([now-w*NS,now],side="right")
                di=z.di.to_numpy()[a:b]; qty=z.batch.to_numpy()[a:b]
                count=qty.sum()
                out.update({f"r{w}_{sc}_count":count,f"r{w}_{sc}_net":sum(di*qty)*r.side,
                            f"r{w}_{sc}_turns":np.count_nonzero(di[1:]!=di[:-1]),
                            f"f{w}_volume_per_brick{sc}":snap["volume"]/(1+count)})
        rows.append(out)
    return rows


def panels():
    orig=pd.read_parquet(CACHE.parent/"routes.parquet")
    late=pd.read_parquet(LATE/"parent_routes.parquet")
    late=late[late.date>"2026-09-01"]
    grid=pd.concat([orig,late],ignore_index=True)
    grid["uid"]="grid/"+grid.decision_ns.astype(str)+"/"+grid.side.astype(str)
    key=["uid","date","decision_ns","side","zone"]
    returns=pd.read_parquet(RETURN_DATA/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    poi=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","center"])
    returns=returns.merge(poi,left_on="id",right_on="event_id",validate="one_to_one")
    returns=returns.rename(columns={"signal":"decision_ns","day":"date","center":"zone"})
    returns["uid"]="return/"+returns.id
    extra=pd.read_parquet(FORWARD/"inputs"/"decisions.parquet").query("bank=='clock'").copy()
    extra["uid"]="return/"+extra.id
    extra=extra.rename(columns={"signal":"decision_ns","day":"date","center":"zone"})
    return pd.concat([grid[key],returns[key],extra[key]],ignore_index=True)


def run():
    frame=panels()
    assert frame.uid.is_unique
    OUT.mkdir(parents=True,exist_ok=True)
    previous=OUT/"features.parquet"
    stored=pd.read_parquet(previous) if previous.exists() else pd.DataFrame(columns=["uid"])
    missing=frame[~frame.uid.isin(stored.uid)]
    with ThreadPoolExecutor(2) as pool:
        data=[r for block in pool.map(per_day,(g for _,g in missing.groupby("date"))) for r in block]
    result=pd.concat([stored,pd.DataFrame(data)],ignore_index=True)
    assert len(result)==len(frame) and result.uid.is_unique
    result.to_parquet(OUT/"features.parquet",index=False)


if __name__=="__main__":
    run()
