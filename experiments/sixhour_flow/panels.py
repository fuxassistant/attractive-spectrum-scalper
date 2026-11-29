"""Read archived input maps; price the separate September route stream on its native BBO."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog
from experiments.poi_route_risk.paths import trace
from experiments.poi_route_risk.prepare import CACHE
from .features import LATE,OUT,PARENT,RETURN_DATA,FORWARD,NS

BASE=["g_risk","g_reward","g_rr","g_source_offset","g_hour","g_spread","g_side",
      "g_range60","g_range30","g_range5","g_trend60","g_trend5"]
RENKO=[f"r{sc}_{field}" for sc in (50,100,200,500) for field in ("count15","idle","direction","trend8","pace8","turn15")]
FLOW=[f"f{w}_{field}" for w in (30,120,600) for field in
      ("volume","n_prints","eff","flips","pace","spread","spread_churn","spread_jump","impact","zone_share","zone_effort","pressure","volume_per_brick100")]
FLOW_SIGNED=[f"f{w}_flow" for w in (30,120,600)]
RETURN_GEOM=["remain","minutes","side","peak","spread","prior_visits","rhour","rtime","k_low","k_high","k_dwell"]
RETURN_RE=[f"r{w}_{sc}_{field}" for w in (30,120,600) for sc in (50,100,200) for field in ("net","turns","count")]
KEY=["decision_ns","side"]


def price_day(g):
    day=g.date.iat[0]
    q=pd.read_parquet(LATE/"map"/day/"quotes.parquet",columns=["available_ns","bid_nano","ask_nano","seg"])
    t=q.available_ns.to_numpy()
    b=q.bid_nano.to_numpy()/NS; a=q.ask_nano.to_numpy()/NS
    seg=q.seg.to_numpy()
    breaks=np.r_[0,np.flatnonzero(seg[1:]!=seg[:-1])+1,len(t)]
    out=[]
    for r in g.itertuples():
        j=t.searchsorted(r.decision_ns,"right")-1
        assert seg[j]>=0 and b[j]==r.bid and a[j]==r.ask
        end=breaks[breaks.searchsorted(j,"right")]
        for h in (9,60):
            record=trace(t[j:end],b[j:end],a[j:end],r.decision_ns,r.side,r.take,r.stop,r.wide_stop,h*60)
            out.append(dict(decision_ns=r.decision_ns,side=r.side,h=h,**record))
    return out


def create():
    grid=pd.read_parquet(CACHE.parent/"routes.parquet")
    registry=catalog()
    grid=grid[grid.date.isin(registry)].copy()
    select=np.array([int(registry[d]["selection_available_ns"]) for d in grid.date])
    assert (grid.decision_ns>=select).all()
    path=pd.read_parquet(CACHE.parent/"paths.parquet").query("h in (9,60)")
    late=pd.read_parquet(LATE/"parent_routes.parquet")
    late=late[late.date>"2026-09-01"]
    with ThreadPoolExecutor(2) as pool:
        records=[r for group in pool.map(price_day,(g for _,g in late.groupby("date"))) for r in group]
    path=pd.concat([path,pd.DataFrame(records)],ignore_index=True)
    grid=pd.concat([grid[["date",*KEY,"zone","target_zone",*BASE,*RENKO]],
                    late[["date",*KEY,"zone","target_zone",*BASE,*RENKO]]],ignore_index=True)
    grid["uid"]="grid/"+grid.decision_ns.astype(str)+"/"+grid.side.astype(str)
    features=pd.read_parquet(OUT/"features.parquet")
    grid=grid.merge(features,on="uid",validate="one_to_one")
    for h in (9,60):
        f=grid.merge(path[path.h==h],on=KEY,validate="one_to_one")
        f=f.rename(columns={"base_cash":"pay","base_exit_ns":"end","wide_cash":"alt_pay","wide_exit_ns":"alt_end",
                            "touch":"reached","mfe":"room"})
        f["target_first"]=f.base_kind.eq("target").astype(float).where(f.pay.notna())
        f["maturity"]=f.decision_ns+(h*60+3)*NS
        assert (f.loc[f.end>=0,"end"]<f.loc[f.end>=0,"maturity"]).all()
        f.sort_values(["date",*KEY]).to_parquet(OUT/f"grid{h}.parquet",index=False)
    returns()


def returns():
    features=pd.read_parquet(OUT/"features.parquet")
    f=pd.read_parquet(RETURN_DATA/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'").copy()
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns"])
    f=f.merge(events,left_on="id",right_on="event_id",validate="one_to_one")
    inp=pd.read_parquet(FORWARD/"inputs"/"decisions.parquet").query("bank=='clock'")
    labels=pd.read_parquet(FORWARD/"outcomes"/"labels.parquet",columns=["id","returns"])
    f=pd.concat([f,inp.merge(labels,on="id",validate="one_to_one")],ignore_index=True)
    f["uid"]="return/"+f.id
    f=f.rename(columns={"day":"date","signal":"decision_ns","returns":"reached"})
    historical=pd.read_parquet(RETURN_DATA/"contact_orders.parquet").query("radius==4")
    sep=pd.read_parquet(FORWARD/"outcomes"/"orders.parquet").query("bank=='clock' and gap==0")
    contacts=pd.concat([historical,sep],ignore_index=True)
    for name,cap in [("pay",4.),("alt_pay",np.inf)]:
        r=contacts[contacts.cap==cap][["id","pnl","end","status"]].rename(columns={"pnl":name,"end":"end" if name=="pay" else "alt_end","status":name+"_status"})
        f=f.merge(r,on="id",validate="one_to_one")
    f=f.merge(features,on="uid",validate="one_to_one")
    f["maturity"]=f.deadline_ns+NS
    f["target_first"]=f.pay_status.eq(1).astype(float).where(f.pay_status>=0)
    f["rhour"]=pd.to_datetime(f.decision_ns,utc=True).dt.tz_convert("America/New_York").dt.hour
    f["rtime"]=np.log1p(f.minutes.clip(lower=0))
    for kind in ("low","high","dwell"):
        f["k_"+kind]=(f.kind==kind).astype(float)
    f.sort_values(["date",*KEY]).to_parquet(OUT/"return.parquet",index=False)


if __name__=="__main__":
    create()
