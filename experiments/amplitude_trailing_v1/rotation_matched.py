"""Past-episode sham retirement controls for lower turnover and live damage recognition."""
import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.amplitude_oracle_v1.run import sha256
from . import rotation_play as p
from . import rotation_option as opt
from .rotation_learn import account
from .rotation_data import CFG,NS
from .quote_null_data import seeded,write_json
from .quote_null_report import interval,resampled_days

REPS=32


@njit(cache=True)
def sham(st,f,g,cutoff,mandatory,fee):
    """An assigned donor age becomes effective at the next reachable flat decision."""
    h=np.zeros(15);known=1.;reason=0;stop=0
    if not g[10]:
        return np.array([1.,0.,0.,0.,0.,0.,0.])
    for i in range(len(st)):
        clock,public,c,touch,side,allowed=st[i]
        if clock<h[8] or (not public and (h[8]<=0 or clock!=h[8])): continue
        if clock>=cutoff and (not mandatory or h[0]>0):
            reason=1;stop=1;break
        if c<0 or not allowed or touch<h[8]:continue
        y=f[c]
        if y[0]==2:
            known=0.;reason=4;break
        if y[0]==3:continue
        opt.apply_trade(h,y,side,fee,g[4])
        if h[0]>=g[1]:
            reason=2;break
        if h[8]>=g[2]:break
    else:
        if g[3]<g[2]: known=0.;reason=3
    return np.array([known,h[4],h[0],h[5],h[12],float(stop),float(reason)])


def stratum(g):
    damaged=False
    if len(g.x):
        z=g.x[0]
        low=max(0.,z[2]);high=max(0.,-z[3])
        broken=max(z[5],z[6])>=.7
        both=min(low,high)>=.18 and z[4]<=.60
        one=max(low,high)>=.45 and min(low,high)<.12 and z[4]<=.65
        damaged=broken or both or one
    return int(g.g[0]),int(g.g[1]),(g.origin//(3600*NS))%24//4,int(damaged)


def bank(games,template,mandatory):
    rows=[]
    for g in games:
        if not g.g[10]: continue
        r,_,_,_=account(g,("structural",template,0.,mandatory),{},"base")
        age=round(r[12]*NS) if r[13]==1 else int(g.g[2])+1
        rows.append((*stratum(g),age))
    return np.asarray(rows,np.int64)


def donor_ages(b,query,aware):
    m,budget,phase,dmg=query
    relevant=b[:,0]==m
    age=b[:,4]
    same_damage=b[:,3]==dmg if aware else np.ones(len(b),bool)
    for mask in (relevant&(b[:,1]==budget)&(b[:,2]==phase)&same_damage,
                 relevant&(b[:,1]==budget)&same_damage,relevant&same_damage,relevant):
        if mask.sum()>=8:return age[mask]
    return age[relevant]


def eval_world(base,out,world,dates):
    save=out/(world+".parquet")
    if save.exists():return pd.read_parquet(save)
    dev=[d for d in dates if d<"2026-03-01"]
    ev=[d for d in dates if "2026-03-01"<=d<"2026-05-01"]
    history=p.read_dates(base,dev,world);future=p.read_dates(base,ev,world)
    rows=[]
    for ti,template in enumerate(p.TEMPLATES):
        for mandatory in (False,True):
            b=bank(history,template,mandatory)
            pools={}
            for cost_id,cost in enumerate(p.COSTS):
                fee=CFG["fee"] if not cost_id else CFG["stress_fee"]
                for g in future:
                    y=account(g,("structural",template,0.,mandatory),{},cost)[0]
                    key=stratum(g)
                    for aware in (False,True):
                        if (key,aware) not in pools:pools[key,aware]=donor_ages(b,key,aware)
                        choices=pools[key,aware]
                        # Common random numbers across costs and worlds.
                        rng=seeded("past-life-retirement",g.day,g.gid,template,mandatory,aware)
                        picks=choices[rng.integers(0,len(choices),size=REPS)]
                        for seed,cut in enumerate(picks):
                            z=sham(g.st,g.f[2*ti+cost_id],g.g,int(cut),mandatory,fee)
                            common=bool(y[0] and z[0])
                            rows.append((world,g.day,g.gid,cost,template,mandatory,aware,seed,int(cut),bool(y[0]),bool(z[0]),
                                         y[1],z[1],int(y[2]),int(z[2]),y[8],z[3],g.g[4],
                                         y[1]-z[1] if common else np.nan))
    cols=("world","date","gid","cost","template","first_required","match_initial_damage","seed","assigned_age_ns",
          "known_structural","known_sham","net_structural","net_sham","fills_structural","fills_sham",
          "dd_structural","dd_sham","risk","paired_net")
    df=pd.DataFrame.from_records(rows,columns=cols)
    df.to_parquet(save,index=False,compression="zstd")
    return df


def run(base,out):
    out.mkdir(exist_ok=True,parents=True)
    dates=json.loads((base/"protocol.json").read_text())["dates"]
    worlds=["real"]+[f"b{b:03d}_s{s:03d}" for b in CFG["null_blocks"] for s in CFG["seeds"]]
    results=[];dayrows=[]
    group=["cost","template","first_required","match_initial_damage"]
    for world in worlds:
        df=eval_world(base,out,world,dates)
        df["penalized"]=df.net_structural-df.net_sham-df.risk*(~df.known_structural)+df.risk*(~df.known_sham)
        df["paired_dd"]=(df.dd_structural-df.dd_sham).where(df.known_structural&df.known_sham)
        for keys,d in df.groupby(group):
            for name in ("paired_net","penalized","paired_dd"):
                by=d.groupby(["seed","date"])[name].mean().unstack().sort_index()
                panel=by.to_numpy();ix=resampled_days(panel.shape[1],1500,5)
                si=seeded("retirement-control-bootstrap",*keys,name).integers(0,REPS,size=(len(ix),REPS))
                mu,lo,hi=interval(panel,ix,si)
                results.append(dict(world=world,**dict(zip(group,keys)),measure=name,effect=mu,lo=lo,hi=hi,
                                    total_games=int(len(d)/REPS),donor_seeds=REPS,
                                    structural_fills=int(d.fills_structural.sum()/REPS),
                                    sham_fills_mean=float(d.fills_sham.sum()/REPS),
                                    structural_unknown=int((~d.known_structural).sum()/REPS),
                                    sham_unknown_mean=float((~d.known_sham).sum()/REPS),
                                    common_games_mean=float(d.paired_net.notna().sum()/REPS)))
                dayrows.extend(dict(world=world,date=date,**dict(zip(group,keys)),measure=name,effect=mu)
                               for date,mu in by.mean(axis=0).items())
    results=pd.DataFrame(results);results.to_csv(out/"same_turnover_controls.csv",index=False)
    dd=pd.DataFrame(dayrows);dd.to_csv(out/"daily.csv",index=False)
    null=[]
    for keys,h in dd.groupby(group+["measure"]):
        panel=h.pivot(index="world",columns="date",values="effect")
        for b in CFG["null_blocks"]:
            ws=[f"b{b:03d}_s{s:03d}" for s in CFG["seeds"]]
            v=panel.loc["real"].to_numpy()[None,:]-panel.loc[ws].to_numpy()
            ix=resampled_days(v.shape[1],1500,5);si=seeded("duration-matched-nulls",*keys,b).integers(0,len(ws),size=(len(ix),len(ws)))
            mu,lo,hi=interval(v,ix,si)
            null.append(dict(**dict(zip(group+["measure"],keys)),block=b,real_minus_null=mu,lo=lo,hi=hi))
    pd.DataFrame(null).to_csv(out/"market_minus_null.csv",index=False)
    write_json(out/"receipt.json",dict(status="COMPLETE",source=sha256(base/"receipt.json"),code=sha256(Path(__file__)),
                                    dates=dates,donor_latest=max(d for d in dates if d<"2026-03-01"),
                                    interpretation="Post-analysis negative-control diagnostic. Retirement clocks sampled from pre-March structural clients in duration/budget/clock strata, optionally initial market damage. Clocks are assigned at recipient origin, no recipient outcome used. OOS realized trade counts are reported, not forced equal. The same declared capital reservation and legal flat decisions apply.",files={
                                        f:sha256(out/f) for f in ["same_turnover_controls.csv","market_minus_null.csv","daily.csv"]}))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    args=a.parse_args()
    with threadpool_limits(limits=1):run(args.base,args.out)
