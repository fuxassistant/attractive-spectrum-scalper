"""Does one more completed rotation identify an executable opportunity in observably similar ranges?"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .build import write_json
from . import spot_bars as sb
from experiments.amplitude_oracle_v1.run import sha256


def gc(source):
    f=pd.read_parquet(source/"zone_snapshots.parquet")
    f=f[(f.scale==360)&~f.tilted].copy()
    return pd.DataFrame(dict(date=f.date,minute=f.origin//60_000_000_000,cycles=f.cycles,
        width=f.width,position=f.position,efficiency=f.efficiency,outside=f.outside,
        strict=f.strict_yes,strict_possible=f.strict_possible,favorable=f.favorable_yes,favorable_possible=f.favorable_possible,
        net=f.reference_net,filled=f.reference_status.eq(1),eligible=1))


def spot(source):
    blocks=[]
    for yr in range(2018,2023):
        with np.load(source/(str(yr)+".npz")) as a:
            t=a["minute"];x=a["x"][:,1,0];y=a["y"][:,1,0].reshape(len(t),18,-1)
        ok=np.isfinite(x[:,0]);x=x[ok];y=y[ok];t=t[ok]
        r=np.maximum(.20,.25*x[:,0,None]);filled=y[...,0]==1;unknown=y[...,0]==2
        net=y[...,1]-.50*filled
        strict=filled&(net>=.50*r-1e-6)&(y[...,2]<=.75*r+1e-6)&(y[...,3]<=r+1e-6)
        fav=filled&(net>1e-6)&(y[...,2]<=1.5*r+1e-6)&(y[...,3]<=2*r+1e-6)
        blocks.append(pd.DataFrame(dict(date=pd.to_datetime(t,unit="m",utc=True).strftime("%Y-%m-%d"),minute=t,
            cycles=x[:,5],width=x[:,0],position=x[:,2],efficiency=x[:,13],outside=x[:,7],
            strict=strict.any(1),strict_possible=(strict|unknown).any(1),
            favorable=fav.any(1),favorable_possible=(fav|unknown).any(1),
            net=net[:,3],filled=filled[:,3],eligible=1)))
    return pd.concat(blocks,ignore_index=True)


def match(f,degree,separation):
    f=f.sort_values(["date","minute"]).reset_index(drop=True)
    fields=["width","position","efficiency","outside"]
    values=f[fields].to_numpy(copy=True);values[:,0]=np.log(values[:,0])
    # Fixed calipers in log width, normalized position, path efficiency and outside-time share.
    cal=np.array([np.log(1.5),.35,.20,.30])
    f["clock_bin"]=f.minute%1440//240
    f["near_lower"]=f.position<=.5
    chosen=[]
    for _,g in f.groupby(["date","clock_bin","near_lower"],sort=True):
        control=g.index[g.cycles.eq(0)].to_numpy()
        treat=g.index[g.cycles.eq(1) if degree==1 else g.cycles.ge(2)].to_numpy()
        used=set()
        for i in treat:
            candidates=control[np.abs(f.minute.to_numpy()[control]-f.minute.iat[i])>=separation]
            if not len(candidates):continue
            dist=np.abs(values[candidates]-values[i])/cal
            admissible=(dist<=1).all(axis=1)
            candidates=candidates[admissible];dist=dist[admissible]
            if not len(candidates):continue
            for j in np.argsort((dist**2).sum(1),kind="stable"):
                case=int(candidates[j])
                if case not in used:
                    used.add(case);chosen.append((i,case));break
    if not chosen:return pd.DataFrame()
    left,right=np.array(chosen).T
    p=pd.DataFrame(dict(date=f.date.to_numpy()[left],treated_minute=f.minute.to_numpy()[left],
                        reference_minute=f.minute.to_numpy()[right],degree=degree))
    for c in ["strict","favorable"]:
        v=f[c].to_numpy(float);u=f[c+"_possible"].to_numpy(float)
        p[c+"_treated"]=v[left];p[c+"_control"]=v[right]
        p[c+"_delta_low"]=v[left]-u[right];p[c+"_delta_high"]=u[left]-v[right]
    for c in ["net","filled","width","position","efficiency","outside"]:
        v=f[c].to_numpy(float)
        p[c+"_treated"]=v[left];p[c+"_control"]=v[right];p[c+"_delta"]=v[left]-v[right]
    return p


def calculate(study,spot_src,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    summary=[];balance=[];tables=[]
    for name,f,separation in [("GC_360s",gc(study),12),("XAUUSD_24m",spot(spot_src),36)]:
        for degree in [1,2]:
            p=match(f,degree,separation)
            if not len(p):continue
            p["market"]=name;tables.append(p)
            for c in ["width","position","efficiency","outside"]:
                balance.append(dict(market=name,degree=degree,var=c,mean_treated=p[c+"_treated"].mean(),
                                    mean_control=p[c+"_control"].mean(),abs_difference=p[c+"_delta"].abs().mean()))
            for c in ["favorable_delta_low","favorable_delta_high","strict_delta_low","strict_delta_high","net_delta","filled_delta"]:
                known=p[p[c].notna()].copy()
                daily=known.groupby("date")[c].agg(["sum","count"])
                rng=np.random.default_rng(1294)
                picks=rng.integers(0,len(daily),(4000,len(daily)))
                boot=(daily["sum"].to_numpy()[picks].sum(1)/daily["count"].to_numpy()[picks].sum(1))
                summary.append(dict(market=name,degree=degree,metric=c,all_treated=int((f.cycles.eq(1) if degree==1 else f.cycles.ge(2)).sum()),
                                    matched=len(p),known=len(known),days=len(daily),diff=known[c].mean(),
                                    low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
    pairs=pd.concat(tables,ignore_index=True);pairs.to_parquet(out/"pairs.parquet",index=False)
    pd.DataFrame(summary).to_csv(out/"effects.csv",index=False);pd.DataFrame(balance).to_csv(out/"balance.csv",index=False)
    write_json(out/"receipt.json",dict(source=sha256(Path(__file__)),gc=sha256(study/"receipt.json"),spot=sha256(spot_src/"complete.json"),
        methodology="Same date, same 4-hour UTC bin and nearer side. Without replacement within comparison. Absolute log-width ratio <=log1.5, normalized position <=.35, efficiency <=.20, outside fraction <=.30. Distinct times separated by 12min GC/36min XAUUSD. Known-effect day bootstrap. Nonrandomized association; matched support is explicitly counted. Research subperiods GC pre-March and spot 2018–22.",
        pairs=sha256(out/"pairs.parquet")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["gc","spot","out"]:p.add_argument(n,type=Path)
    a=p.parse_args();calculate(a.gc,a.spot,a.out)
