"""Distinguish apparent trend persistence from the shorter distance to an old outer barrier."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .dataset import OUT
from .direct_week import source
from .touch_paths import race
from .touch_account import account,cluster_ci,split_groups


def per_day(args):
    d,frame=args
    raw,t,b,a,seg=tape(d)
    keep=np.r_[t[1:]!=t[:-1],True]
    if not keep.all():t,b,a,seg=(x[keep] for x in (t,b,a,seg))
    native=(raw,t,b,a,seg);mid=(b+a)/20.
    rows=[]
    for r in frame.itertuples():
        track=1 if r.status==1 else -1
        i=index_at(raw,t,seg,r.cross)
        if i<0:raise ValueError("Resolved checkpoint has no observed quote")
        path_side=int(r.side*track)
        for radius in [1,2,3,4,5]:
            code,cross,end,carry,fade=race(native,mid,i,r.cross,r.deadline,path_side,mid[i],radius)
            rows.append(dict(id=r.id,day=r.day,split=r.split,step=r.step,radius=radius,track=track,signal=r.cross,
                             initial_edge=r.edge,side=path_side,price=mid[i],remaining_minutes=(r.deadline-r.cross)/60.e9,
                             status=code,cross=cross,end=end,continuation=carry,recoil=fade))
    return rows


def run():
    f,cal=source()
    pre,_=split_groups(pd.read_parquet(OUT/"touch_prefixes.parquet"),f)
    old=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge'").copy()
    checkpoints=old[old.radius.isin([1,3])&old.status.gt(0)].rename(columns={"radius":"step"})
    checkpoints=checkpoints.merge(f[["id","side","deadline","split"]],on="id",validate="many_to_one")
    checkpoints=checkpoints.merge(pre[["id","edge","arrival_strong","initial_strong","three_forward"]],on="id",validate="many_to_one")
    with ThreadPoolExecutor(1) as pool:
        rows=[r for block in pool.map(per_day,checkpoints.groupby("day")) for r in block]
    new=pd.DataFrame(rows)
    new.to_parquet(OUT/"touch_recentered_races.parquet",index=False)
    out=[];accounts=[]
    for (step,radius,split),g in new.groupby(["step","radius","split"]):
        g=g.merge(pre[["id","arrival_strong","three_forward"]],on="id",validate="many_to_one")
        dates=cal.loc[cal.split.eq(split),"day"]
        segments=dict(all=np.ones(len(g),bool),first_continued=g.track.eq(1),first_recoiled=g.track.eq(-1),
                      strong_then_continued=g.track.eq(1)&g.arrival_strong,
                      three_then_continued=g.track.eq(1)&g.three_forward)
        for name,mask in segments.items():
            v=g[mask]
            if not len(v):continue
            lo,hi=cluster_ci(v)
            hit=v.status.isin([1,2])
            out.append(dict(step=step,radius=radius,split=split,cell=name,origins=len(v),continued=v.status.eq(1).sum(),
                            reversed=v.status.eq(2).sum(),timeout=v.status.eq(0).sum(),unknown=v.status.lt(0).sum(),
                            prob_persist=v.status[hit].eq(1).mean(),lo=lo,hi=hi,cont_cash=v.continuation.mean(),
                            recoil_cash=v.recoil.mean(),known_cash=v.continuation.count()))
            for direction,action in [("carry",1),("fade",-1)]:
                a,_,_=account(v,np.full(len(v),action),dates)
                accounts.append(dict(step=step,radius=radius,split=split,cell=name,direction=direction,**a))
    pd.DataFrame(out).to_csv(OUT/"touch_recentered_census.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"touch_recentered_accounts.csv",index=False)
    relative=[]
    # Compare the actual two barriers on the old coordinates to the new equal distances.
    for step,outer in [(1,3),(1,5),(3,5)]:
        cases=checkpoints[checkpoints.step.eq(step)].copy()
        cases["track"]=np.where(cases.status==1,1,-1)
        old_outer=old[old.radius.eq(outer)][["id","status","cross"]]
        fresh=new[new.step.eq(step)&new.radius.eq(outer-step)][["id","status"]]
        if not len(fresh):raise ValueError("Missing matched new radius")
        joined=cases.merge(old_outer,on="id",suffixes=("","_outer")).merge(fresh,on="id",suffixes=("","_fresh"))
        for (split,track),v in joined.groupby(["split","track"]):
            both=v[v.status_outer.isin([1,2])&v.status_fresh.isin([1,2])]
            old_cont=both.status_outer.eq(both.status)
            fresh_cont=both.status_fresh.eq(1)
            relative.append(dict(step=step,old_outer=outer,new_each=outer-step,split=split,track=track,n=len(v),
                                both_resolved=len(both),old_persist=old_cont.mean(),new_persist=fresh_cont.mean(),
                                old_cont_count=old_cont.sum(),new_cont_count=fresh_cont.sum(),
                                same_publication=(v.cross_outer==v.cross).sum()))
    pd.DataFrame(relative).to_csv(OUT/"touch_old_vs_recentered.csv",index=False)


if __name__=="__main__":run()
