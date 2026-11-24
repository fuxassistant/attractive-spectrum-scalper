"""Matched horizontal and inclined ranges at identical observation clocks and risk/execution rules."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def gc(root):
    f=pd.read_parquet(root/"zone_snapshots.parquet")
    f=f[f.scale.eq(360)]
    return f.rename(columns=dict(origin="clock",slope_half_w="drift",favorable_yes="fav",strict_yes="strict",
         reference_net="cash",reference_status="status"))[["date","clock","tilted","drift","fav","strict","cash","status"]]


def spot(root):
    blocks=[]
    for yr in range(2018,2023):
        with np.load(root/(str(yr)+".npz")) as a:
            t=a["minute"];xx=a["x"][:,1];yy=a["y"][:,1]
        for tilt in [0,1]:
            x=xx[:,tilt];y=yy[:,tilt].reshape(len(x),18,-1);ok=np.isfinite(x[:,0])
            x,y,clock=x[ok],y[ok],t[ok]
            risk=np.maximum(.20,.25*x[:,:1])
            good=y[...,0]==1;cash=y[...,1]-.5*good
            fav=good&(cash>1e-6)&(y[...,2]<=1.5*risk+1e-6)&(y[...,3]<=2*risk+1e-6)
            st=good&(cash>=.5*risk-1e-6)&(y[...,2]<=.75*risk+1e-6)&(y[...,3]<=risk+1e-6)
            blocks.append(pd.DataFrame(dict(date=pd.to_datetime(clock,unit="m",utc=True).strftime("%Y-%m-%d"),clock=clock,
                tilted=bool(tilt),drift=x[:,1],fav=fav.any(1),strict=st.any(1),cash=cash[:,3],status=y[:,3,0])))
    return pd.concat(blocks,ignore_index=True)


def report(data,label):
    key=["date","clock"]
    a=data[~data.tilted];b=data[data.tilted]
    group=a.merge(b,on=key,suffixes=("_flat","_tilt"),validate="one_to_one")
    known=group.status_flat.ne(2)&group.status_tilt.ne(2)
    both_filled=group.status_flat.eq(1)&group.status_tilt.eq(1)
    for shape in ["flat","tilt"]:
        group["fill_"+shape]=group["status_"+shape].eq(1).astype(float).where(known)
        group["cash_on_both_fills_"+shape]=group["cash_"+shape].where(both_filled)
    group["band"]=pd.cut(group.drift_tilt.abs(),[-np.inf,.20,.75,1.5,np.inf],labels=["<0.2","0.2-0.75","0.75-1.5",">1.5"])
    total=len(group)
    res=[]
    for band,z in [("all",group)]+list(group.groupby("band",observed=True)):
        for metric in ["fav","strict","cash","fill","cash_on_both_fills"]:
            values=z[metric+"_tilt"].astype(float)-z[metric+"_flat"].astype(float)
            available=values.notna()
            days=z[["date"]].assign(diff=values).loc[available].groupby("date").agg(s=("diff","sum"),n=("diff","size"))
            if not len(days):continue
            rng=np.random.default_rng(731);i=rng.integers(0,len(days),(4000,len(days)))
            b=days.s.to_numpy()[i].sum(1)/days.n.to_numpy()[i].sum(1)
            res.append(dict(market=label,band=str(band),metric=metric,dates=len(days),both_eligible=total,
                in_band=len(z),known=int(available.sum()),flat=z.loc[available,metric+"_flat"].mean(),
                tilt=z.loc[available,metric+"_tilt"].mean(),delta=values.mean(),low=np.quantile(b,.025),high=np.quantile(b,.975)))
    return res,dict(flat=int((~data.tilted).sum()),tilted=int(data.tilted.sum()),both=total)


def run(g,s,out):
    out.mkdir(parents=True,exist_ok=False);rows=[];totals={}
    for a,name in [(gc(g),"GC_360s"),(spot(s),"XAUUSD_24m")]:
        block,tot=report(a,name);rows.extend(block);totals[name]=tot
    result=out/"matched_shapes.csv";pd.DataFrame(rows).to_csv(result,index=False)
    write_json(out/"receipt.json",dict(gc=sha256(g/"receipt.json"),spot=sha256(s/"complete.json"),source=sha256(Path(__file__)),
        admissions=totals,results=sha256(result),definition="Ex ante geometry, exact common times. Both shapes have common menu size, but can choose different nearer sides; strict/favorable are lower existence bounds. Cash is the same fixed plan family under each shape. Day-cluster confidence intervals describe associations."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ["gc","spot","out"]:p.add_argument(k,type=Path)
    a=p.parse_args();run(a.gc,a.spot,a.out)
