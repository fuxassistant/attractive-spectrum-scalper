"""Opportunity-blind periodic and random clock controls for voluntary turnover."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import SCRATCH
from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .market import DEST,commands


def choices(clock):
    result=[]
    for modulus in (2,3,4,6,8):
        for phase in range(modulus):
            result.append(("periodic",modulus,phase,(clock//180_000)%modulus==phase))
    for seed in range(64):
        u=np.random.default_rng(2026112900+seed).random(len(clock))
        for p in (.125,.2,.3,.4,.5,.65,.8):result.append(("random",p,seed,u<p))
    return result


def run(cost,seed=31,training_encoder=False,tag=None):
    run=SCRATCH/f"seed{seed}_oneway{cost:g}"
    out=DEST/"hysteresis"/(tag or run.name)/"throttle"
    out.mkdir(exist_ok=True,parents=True)
    market=commands("enriched_adaptive",run)
    original=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    dates=set(original.loc[original["spot_rt_0"].notna(),"day"])
    masks=choices(market.available_ms.to_numpy(np.int64))
    records=[]
    reference=pd.read_csv(out.parent/"actor_daily.csv").query("anchor=='source_open_equity' and rt==.25 and rule=='unmodified'").set_index("day")
    for data,config,week,full,ids,emb,head in weekly_context(cost,seed,training_encoder=training_encoder):
        for day,p in full.groupby("day"):
            if day not in dates:continue
            ix=ids[p.index];calendar=p.calendar_index.to_numpy()
            args=(emb[p.index],p[BOOK_FIELDS].to_numpy(float),data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],*head,
                float(p.equity_before.iloc[0]),config.initial_equity,config.minimum_equity,config.max_leverage,.25,-1.)
            check=run_native(*args,np.ones(len(p),dtype=np.bool_))
            np.testing.assert_allclose(check[0],reference.loc[day,"spot"],rtol=0,atol=1e-7,equal_nan=True)
            assert check[1]==reference.loc[day,"turnover"]
            for family,frequency,number,admit in masks:
                net,turn,entries,*_=run_native(*args,admit[calendar])
                records.append(dict(week=week,day=day,family=family,frequency=frequency,number=number,net=net,
                    turnover=turn,entries=entries))
        print(week,len(records),flush=True)
    frame=pd.DataFrame(records)
    frame.to_parquet(out/"daily.parquet",index=False,compression="zstd")
    rows=[]
    for (family,frequency,number),g in frame.groupby(["family","frequency","number"]):
        q=g.dropna(subset=["net"])
        rows.append(dict(family=family,frequency=frequency,number=number,days=len(q),
            net=q.net.sum(),turnover=q.turnover.sum(),entries=q.entries.sum(),median_day=q.net.median(),
            green=q.net.gt(0).sum(),no_best_day=q.net.sum()-q.net.max(),
            median_week_subtotal=q.groupby("week").net.sum().median()))
    res=pd.DataFrame(rows);res.to_csv(out/"variants.csv",index=False)
    res=res[res.days.eq(16)]
    expected=pd.read_csv(out.parent/"paired16.csv").query("anchor=='source_open_equity' and rt==.25")
    control=[]
    for aref in expected.itertuples():
        for tolerance in (0.,.05):
            for group in ("periodic","random"):
                c=res[res.family.eq(group)&res.turnover.sub(aref.turnover).abs().le(aref.turnover*tolerance+1e-8)]
                control.append(dict(rule=aref.rule,family=group,target_turnover=aref.turnover,target_net=aref.net,
                    tolerance=tolerance,n=len(c),net_median=c.net.median(),net_p05=c.net.quantile(.05),
                    net_p95=c.net.quantile(.95),net_max=c.net.max(),share_as_good=c.net.ge(aref.net-1e-8).mean(),
                    median_turnover=c.turnover.median(),median_no_best_day=c.no_best_day.median()))
    pd.DataFrame(control).to_csv(out/"matched.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cost",type=float)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--training-encoder",action="store_true")
    p.add_argument("--tag")
    args=p.parse_args()
    run(args.cost,args.seed,args.training_encoder,args.tag)
