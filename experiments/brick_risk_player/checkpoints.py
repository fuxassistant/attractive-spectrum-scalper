"""Secondary diagnostic: when an open trade reaches N bodies, close on a nonpositive mark."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .build import OUT,KEY,tape,asof
from .evaluate import walk
from .paths import LAT,NS
from experiments.small_take_player.context import main_hours


def day_frames(job):
    day,f=job
    dest=OUT/"days"/day
    y=pd.read_parquet(dest/"oracle.parquet")
    arm=pd.read_parquet(dest/"arms.parquet").query("arm=='trail4'")
    v=f.merge(arm,on=KEY).merge(y[y.horizon.str.startswith("r")],on=KEY,suffixes=("","_check"))
    raw,t,b,a,seg=tape(day)
    rows=[]
    for r in v.itertuples():
        stamp=r.end_ns_check
        row=dict(day=day,part=r.part,bank=r.bank,id=r.id,signal_ns=r.signal_ns,priority=r.priority,
                 horizon=r.horizon,base_cash=r.cash,base_end=r.end_ns,alive=False,cut=False,
                 check_cash=np.nan,check_end=-1,mark=r.last)
        if r.status=="complete":
            s=asof(raw,t,seg,r.entry_ns);k=asof(raw,t,seg,stamp)
            if s>=0 and k>=s and seg[s]==seg[k]:
                liq=b if r.side==1 else a
                paid=a[s] if r.side==1 else b[s]
                marks=r.side*(liq[s:k+1]-paid)
                peak=np.maximum.accumulate(marks)
                floor=np.where(peak>=20,peak-20,np.where(peak>=10,-20,-40))
                assert r.last==marks[-1]/10
                row["alive"]=not (marks<=floor).any()
                if row["alive"]:
                    row["cut"]=bool(marks[-1]<=0)
                    due=stamp+LAT
                    j=asof(raw,t,seg,due)
                    if j>=k and seg[j]==seg[s]:
                        row.update(check_cash=r.side*(liq[j]-paid)/10,check_end=due)
        rows.append(row)
    return pd.DataFrame(rows)


def main(dest=OUT):
    d=pd.read_parquet(dest/"decisions.parquet")
    f=d[d.part.isin(["archive","sep_early","sep_late"]) & d.request_full]
    with ProcessPoolExecutor(2) as pool:
        v=pd.concat(list(pool.map(day_frames,f.groupby("day"))),ignore_index=True)
    v.to_parquet(dest/"checkpoint_positions.parquet",index=False)
    rng=np.random.default_rng(71431)
    rows=[]
    for (day,h),group in v.groupby(["day","horizon"]):
        g=group.sort_values(["signal_ns","priority","bank","id"])
        alive=g.alive.to_numpy()
        cuts=g.cut.to_numpy()
        placed=np.flatnonzero(alive)
        cap=main_hours(day)[1]
        ts=g.signal_ns.to_numpy()
        starts=np.zeros(len(g),dtype=int)
        for rep in range(-2,200):
            cut=(np.zeros(len(g),dtype=bool) if rep==-2 else cuts.copy())
            if rep>=0:cut[placed]=cuts[rng.permutation(placed)]
            ends=np.where(cut,g.check_end,g.base_end)[:,None]
            cash=np.where(cut,g.check_cash,g.base_cash)[:,None]
            chosen,net,unknown=walk(ts,starts,ends,cash,cap)
            rows.append(dict(day=day,part=g.part.iat[0],horizon=h,rep=rep,n=chosen.sum(),
                             live=(chosen&alive).sum(),closed=(chosen&cut).sum(),net=net,unknown=unknown))
    a=pd.DataFrame(rows)
    a.to_parquet(dest/"checkpoint_daily.parquet",index=False)
    a.groupby(["part","horizon","rep"])[["n","live","closed","net","unknown"]].sum().to_csv(dest/"checkpoint_accounts.csv")


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--venue",action="store_true")
    main(OUT/"venue_model" if ap.parse_args().venue else OUT)
