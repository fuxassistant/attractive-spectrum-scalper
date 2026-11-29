"""As-of price-area scorecards on genuinely reachable fixed-center collector states."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import rotation_play as p
from .rotation_learn import account
from .rotation_data import CFG,NS
from .quote_null_data import write_json
from .quote_null_report import interval,resampled_days
from experiments.amplitude_oracle_v1.run import sha256


def structure(z):
    low=max(0.,z[2]);high=max(0.,-z[3])
    if max(z[5],z[6])>=.70: return "sustained_outside"
    if min(low,high)>=.18 and z[4]<=.60: return "two_walls_in"
    if max(low,high)>=.45 and min(low,high)<.12 and z[4]<=.65: return "one_wall_in"
    if z[4]>=1.4: return "expanded"
    return "other"


def availability(games):
    rows=[]
    for g in games:
        _,tr,_,_=account(g,("take_all","center",0.,False),{},"base",trace=True)
        prior_side=0
        for gate in tr:
            if not gate[4]: continue
            i=int(gate[0]);cid=int(gate[2]);side=int(gate[3]);z=g.x[i]
            risk=g.g[4];width=g.g[5]
            rawroom=side*(.5-z[0])*width
            half_spread=z[1]*width/2
            aftercost_room=rawroom-half_spread-CFG["fee"]
            structure_name=structure(z)
            own="initial" if gate[6]==0 else "same" if side==prior_side else "opposite"
            row=dict(date=g.day,world=g.world,gid=g.gid,cid=cid,minutes=int(g.g[0]),budget=int(g.g[1]),
                     visited_clock_ns=g.origin+int(gate[1]),side=side,phase=structure_name,trade_memory=own,
                     confirmed_seen=int(z[10]),observed_alternations=int(z[11]),initial_cycles=int(g.g[6]),
                     evidence="round_trip_seen" if z[11]>=2 or g.g[6]>=1 else "no_round_trip_seen",
                     prior_paid=int(gate[6]),prior_loss_streak=int(gate[8]),
                     paid_history="no_prior" if gate[6]==0 else "losses_2_plus" if gate[8]>=2 else "last_loss" if gate[8]>0 else "nonloss",
                     room_r=aftercost_room/risk,room_band="below_0.5R" if aftercost_room<.5*risk else "0.5_to_1R" if aftercost_room<risk else "at_least_1R",
                     side_room=rawroom,observed_spread=half_spread*2,risk=risk,usd_fee=CFG["fee"],
                     remaining_sec=(g.g[2]-gate[1])/NS)
            for j,tp in enumerate(p.TEMPLATES):
                f=g.f[2*j,cid]
                row[tp+"_status"]=int(f[0]);row[tp+"_net"]=f[1];row[tp+"_mae"]=f[2];row[tp+"_giveback"]=f[4]
                row[tp+"_strict"]=int(np.isfinite(f[1]) and f[1]+1e-8>=.5*risk and f[2]<=.75*risk+1e-8 and f[4]<=risk+1e-8)
                row[tp+"_favorable"]=int(np.isfinite(f[1]) and f[1]>1e-8 and f[2]<=1.5*risk+1e-8 and f[4]<=2*risk+1e-8)
            rows.append(row)
            if gate[5]==2 and g.f[0,cid,0]==1: prior_side=side
    return pd.DataFrame(rows)


def stats(d):
    center=d.center_status==1;far=d.far_status==1;paired=center&far
    diff=(d.far_net-d.center_net).where(paired)
    day=diff.groupby(d.date).mean().dropna()
    if len(day):
        mu,lo,hi=interval(day.to_numpy()[None,:],resampled_days(len(day),1200,min(5,len(day))))
    else:mu=lo=hi=np.nan
    return dict(clocks=len(d),dates=d.date.nunique(),center_complete=int(center.sum()),far_complete=int(far.sum()),
                center_unknown=int((d.center_status==2).sum()),far_unknown=int((d.far_status==2).sum()),
                paired_complete=int(paired.sum()),center_net_mean=d.loc[center,"center_net"].mean(),
                far_net_mean=d.loc[far,"far_net"].mean(),paired_far_minus_center=mu,diff_low=lo,diff_high=hi,
                center_success=int((d.loc[center,"center_net"]>1e-8).sum()),far_success=int((d.loc[far,"far_net"]>1e-8).sum()),
                center_favorable=int(d.center_favorable.sum()),far_favorable=int(d.far_favorable.sum()),
                center_strict=int(d.center_strict.sum()),far_strict=int(d.far_strict.sum()),
                center_p95_mae=d.loc[center,"center_mae"].quantile(.95),far_p95_mae=d.loc[far,"far_mae"].quantile(.95),
                quoted_room_r_median=d.room_r.median(),source="own paid center take-all path")


def run(base,out):
    info=json.loads((base/"protocol.json").read_text())
    worlds=["real"]+[f"b{b:03d}_s{s:03d}" for b in CFG["null_blocks"] for s in CFG["seeds"]]
    out.mkdir(parents=True,exist_ok=True)
    tables=[];rows=[]
    for w in worlds:
        path=out/(w+".parquet")
        if path.exists(): table=pd.read_parquet(path)
        else:
            table=availability(p.read_dates(base,info["dates"],w))
            table.to_parquet(path,index=False,compression="zstd")
        table["period"]=np.where(table.date<"2026-03-01","pre_March","March_April")
        for period,d in table.groupby("period"):
            for field in ("phase","trade_memory","evidence","room_band","paid_history","side"):
                for value,sub in d.groupby(field):
                    rows.append(dict(world=w,period=period,axis=field,region=value,**stats(sub)))
            for (phase,evidence),sub in d.groupby(["phase","evidence"]):
                rows.append(dict(world=w,period=period,axis="phase_by_observed_roundtrip",region=phase+"__"+evidence,**stats(sub)))
        tables.append(dict(world=w,rows=len(table),sha256=sha256(path)))
    name="causal_gate_groups.csv";pd.DataFrame(rows).to_csv(out/name,index=False)
    write_json(out/"receipt.json",dict(status="COMPLETE",dataset=sha256(base/"receipt.json"),code=sha256(Path(__file__)),
                                      groups_sha256=sha256(out/name),table_hashes=tables,
                                      caveat="Predetermined group conditions are observed before entry. Same-entry alternatives isolate change of bracket on a single position. Groups represent descriptive histories; far outcomes do not constitute jointly attainable earnings on the center collector path. Each synthetic world supplies its own collector states."))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    args=a.parse_args()
    with threadpool_limits(limits=1):run(args.base,args.out)
