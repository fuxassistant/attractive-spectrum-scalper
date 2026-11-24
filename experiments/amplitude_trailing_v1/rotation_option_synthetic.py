"""Controlled repeated rotation tapes with native tick fills and visible/decoupled local cues."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import seeded,write_json
from .quote_null_report import interval,resampled_days
from .rotation_data import CFG,NS,one_world,schedule
from . import rotation_play as p
from . import rotation_option_learn as opt

CELLS=180
PICK=(2,12,22)
CUES=("busy","calm","drift")
OUTCOMES=("center_reversal","far_extension","failed_return")


def fake_day(date,placebo):
    start=pd.Timestamp(date,tz="UTC").value
    seconds=np.arange(20*3600+31*60,dtype=np.int64)
    t=start+seconds*NS
    mid=np.full(len(t),30000,dtype=np.int64)
    ok=np.zeros(len(t),dtype=bool)
    slots=schedule(date)
    rng=seeded("rotation-synthetic-world",date)
    chosen=[(idx,*slots[idx]) for idx in PICK]
    marks=[]
    for gid,s,end,_ in chosen:
        cells=(end-s)//CELLS
        cues=rng.permutation(np.resize(np.arange(3),cells))
        true=cues.copy()
        noise=rng.random(cells)<.10
        true[noise]=rng.integers(0,3,int(noise.sum()))
        future=seeded("rotation-synthetic-placebo",date,gid).permutation(true) if placebo else true
        width=int(rng.integers(64,88));low=int(rng.integers(27500,30500))
        pre=np.arange(720)
        phase=np.mod(pre,120)
        formation=np.where(phase<60,phase/60,(120-phase)/60)
        mid[s-720:s]=low+np.rint(width*formation).astype(np.int64)
        mid[s:end+1]=low+width//2
        ok[s]=True
        for j,(cue,kind) in enumerate(zip(cues,future)):
            offset=s+j*CELLS
            side=1 if rng.random()<.5 else -1
            t0=np.arange(95,dtype=float)
            if cue==0:
                observed=.50+.13*np.sin(2*np.pi*t0/9)
            elif cue==1:
                observed=.50+.015*np.sin(2*np.pi*t0/23)
            else:
                observed=np.linspace(.87,.37,len(t0))
            observed+=rng.normal(0,.003,len(t0))
            anchors=[94,103,106,109,116,119]
            path=[observed[-1],.17,.09,.09,.30,.31]
            if kind==0:
                anchors += [130,137,149,166,179]
                path += [.57,.51,.24,-.19,.50]
            elif kind==1:
                anchors += [130,142,157,167,179]
                path += [.56,.69,.94,.88,.50]
            else:
                anchors += [127,141,158,170,179]
                path += [.21,.03,-.21,-.08,.50]
            shaped=np.r_[observed[:-1],np.interp(np.arange(94,CELLS),anchors,path)]
            if side==-1: shaped=1-shaped
            mid[offset:offset+CELLS]=low+np.rint(width*shaped).astype(np.int64)
            # This public availability window is identical in both worlds,
            # fixed in advance of applying any cue or realised outcome.
            ok[offset+110:offset+122]=True
            marks.append(dict(date=date,gid=gid,cell=j,start_ns=int(start+offset*NS),side=side,
                              cue=CUES[cue],future=OUTCOMES[kind]))
    day=episodes.NativeDay(date,"SYNTHETIC",int(t[0]),t,(mid-1)/10.,(mid+1)/10.,
                           np.ones(len(t),np.int32),np.zeros(len(t),np.int32),t,ok,np.zeros(len(t),np.int32),
                           5.,"deterministic-planted-process","synthetic")
    return day,pd.DataFrame(marks)


def build(out,dates):
    if (out/"receipt.json").exists(): return
    out.mkdir(parents=True,exist_ok=True);days=out/"days";days.mkdir(exist_ok=True)
    hashes=[];masks=[]
    for date in dates:
        folder=days/date;folder.mkdir(exist_ok=True)
        tabs=[[],[],[]]
        for world,placebo in (("planted",False),("placebo",True)):
            day,truth=fake_day(date,placebo)
            for j,tab in enumerate(one_world(day,world,CFG)):
                tabs[j].append(tab[tab.gid.isin(PICK)])
            masks.append(truth.assign(world=world))
        d={}
        for name,parts in zip(["games","states","fills"],tabs):
            path=folder/(name+".parquet");pd.concat(parts).to_parquet(path,index=False,compression="zstd")
            d[name]=sha256(path)
        hashes.append(dict(date=date,files=d))
    pd.concat(masks,ignore_index=True).to_parquet(out/"generator_truth.parquet",index=False,compression="zstd")
    write_json(out/"protocol.json",dict(dates=dates,conditions=list(CUES),outcomes=list(OUTCOMES),cell_s=CELLS,
        scope="Three exogenous research slots per date; entry admission only in predeclared windows; all prices and ranges synthetic; raw BBO executor, keep original costs. Target generating relation has 10 percent random replacement; placebo randomly permutes outcome categories within the same game.",
        source={p:sha256(Path(__file__).parent/p) for p in ("rotation_option_synthetic.py","rotation_data.py","rotation_option.py","rotation_option_learn.py")}))
    write_json(out/"receipt.json",dict(status="COMPLETE",worlds=["planted","placebo"],days=hashes))


def run(out,dates):
    build(out,dates)
    study=out/"analysis"
    study.mkdir(exist_ok=True)
    dev=[d for d in dates if d<"2026-03-01"];ev=[d for d in dates if d>="2026-03-01"]
    roles=["planted","placebo"]
    for w in roles: opt.train((out,study,w,dev))
    write_json(study/"all_frozen.json",dict(worlds={w:sha256(study/"worlds"/w/"frozen.json") for w in roles}))
    ac=[];dec=[]
    for w in roles:
        games=p.read_dates(out,ev,w);folder=study/"worlds"/w
        fr=json.loads((folder/"frozen.json").read_text());ds=np.load(folder/"weights.npz")
        specs={role:tuple(s) for role,s in fr["policies"].items()}
        specs.update(cash=opt.FULL,first=opt.FIRST,always_center=("always_center",0.,False,-1),
                     always_far=("always_far",0.,False,-1),teacher=("teacher",0.,False,-1))
        for cost in p.COSTS:
            for name,s in specs.items():
                model=ds["teacher"] if s[0]=="teacher" else ds["model"]
                a,t=opt.simulate(games,s,model,ds["teacher"],cost,name,trace=name in fr["policies"])
                ac.append(a)
                if not t.empty: dec.append(t)
    accounts=pd.concat(ac,ignore_index=True)
    accounts.to_parquet(study/"accounts.parquet",index=False,compression="zstd")
    trace=pd.concat(dec,ignore_index=True)
    truth=pd.read_parquet(out/"generator_truth.parquet")
    tr=trace[(trace.fresh==1)&(trace.clock_off>=0)].copy()
    tr["cell"]=(tr.clock_off//(NS*CELLS)).astype(int)
    tr.merge(truth[["world","date","gid","cell","cue","future"]],on=["world","date","gid","cell"],validate="many_to_one").groupby(
        ["world","cost","role","cue","action"]).size().rename("states").to_csv(study/"actions_by_cue.csv")
    rows=[]
    for (w,cost,role),d in accounts.groupby(["world","cost","role"]):
        x=d.groupby("date").banked_net.mean().to_numpy()
        mu,lo,hi=interval(x[None,:],resampled_days(len(x),2000,5))
        rows.append(dict(world=w,cost=cost,role=role,games=len(d),paid=int(d.fills.sum()),
                         net_total=float(d.banked_net.sum()),per_game=mu,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(study/"summary.csv",index=False)
    rows=[]
    for (cost,role),d in accounts.groupby(["cost","role"]):
        pv=d.pivot(index=["date","gid"],columns="world",values="banked_net")
        x=(pv.planted-pv.placebo).groupby(level=0).mean().to_numpy()
        mu,lo,hi=interval(x[None,:],resampled_days(len(x),2000,5))
        rows.append(dict(cost=cost,role=role,planted_minus_placebo=mu,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(study/"sensitivity.csv",index=False)
    write_json(study/"receipt.json",dict(status="COMPLETE",seal=sha256(study/"all_frozen.json"),
        files={f:sha256(study/f) for f in ("accounts.parquet","actions_by_cue.csv","summary.csv","sensitivity.csv")}))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);args=a.parse_args()
    dates=[d for d in episodes.development_days() if "2025-10-01"<=d<"2026-05-01"]
    with threadpool_limits(limits=1): run(args.out,dates)
