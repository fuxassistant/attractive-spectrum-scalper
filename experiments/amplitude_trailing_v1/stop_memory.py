"""Mature history of the stopped absolute price; clocked by native BBO publication."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes
from experiments.price_level_memory_v1 import memory
from .build import HERE,sha256,write_json

NS=memory.NS
WIDTH=5*memory.TICK
ADDR=("true","inner","outer")
FIELD=list(memory.FIELDS[:11])


def gates(study):
    s=pd.read_parquet(study/"stop_v1/states.parquet",columns=["entry_id","date","breach_ns","side","origin_id"]).rename(columns={"breach_ns":"gate_ns"})
    s["delay_s"]=0
    z=pd.read_parquet(study/"stop_delay_v1/states.parquet",filters=[("active","=",1),("delay_s","=",3)],
                      columns=["entry_id","date","observation_ns","side","origin_id","delay_s"]).rename(columns={"observation_ns":"gate_ns"})
    q=pd.concat([s,z],ignore_index=True).merge(pd.read_parquet(study/"entries.parquet",columns=["entry_id","stop_level"]),
                                             on="entry_id",validate="m:1")
    return q.sort_values(["date","gate_ns","entry_id","delay_s"]).reset_index(drop=True).rename_axis("gate_id").reset_index()


def requests(q,catalog,cfg):
    dates={d:pd.Timestamp(d,tz="UTC").value for d in catalog}
    bydate={}
    for row in q.itertuples(index=False):
        symbol=catalog[row.date]["entry"]["selection"]["symbol"]
        b=int(np.rint(row.stop_level*NS))//WIDTH
        for w,(a,z) in cfg["windows"].items():
            start=row.gate_ns-a*NS;stop=row.gate_ns-z*NS
            for d in pd.date_range(pd.Timestamp(start,unit="ns",tz="UTC").normalize(),
                                   pd.Timestamp(stop,unit="ns",tz="UTC").normalize()):
                ds=d.strftime("%Y-%m-%d")
                if ds not in dates or catalog[ds]["entry"]["selection"]["symbol"]!=symbol:continue
                l=max(start,dates[ds]);r=min(stop,dates[ds]+86400*NS)
                if r<=l:continue
                bydate.setdefault(ds,[]).append((row.gate_id,w,l,r,row.gate_ns,b,b+2*row.side,b-2*row.side))
    return bydate


def compute(day,req,out):
    dest=out/"by_source"/(day+".parquet")
    if dest.exists():return dict(date=day,hash=sha256(dest),reuse=True)
    d=episodes.load_native(day)
    frame=pd.DataFrame(req,columns=["gate_id","window","begin","end","gate_ns",*ADDR])
    qt,idx=np.unique(d.t_ns[::-1],return_index=True);idx=len(d.t_ns)-1-idx
    bid=np.rint(d.bid[idx]*NS).astype(np.int64);ask=np.rint(d.ask[idx]*NS).astype(np.int64)
    segment=d.segment[idx].astype(np.int64);good=segment>=0
    base=int((bid[good].min()//WIDTH))-1;bins=int(ask[good].max()//WIDTH)+2-base
    wanted=np.unique(frame[list(ADDR)].to_numpy().ravel())
    selected=np.where((wanted>=base)&(wanted<base+bins))[0]
    query=np.unique(frame[["begin","end"]].to_numpy().ravel())
    summary=np.zeros((len(query),len(wanted),12),dtype=np.float64)
    summary[:,:,11]=np.nan
    covered=np.zeros(len(query))
    # The original engine computes all instrument bins. Keep peak output memory
    # bounded even on a wide day and retain only the prespecified queried bins.
    step=max(1,(224*1024**2)//(len(memory.FIELDS)*bins*8))
    for a in range(0,len(query),step):
        b=min(a+step,len(query))
        obs,stats=memory._snapshots(qt,bid,ask,good,segment,query[a:b],base,bins,WIDTH,
                                    memory.TICK,5*NS)
        covered[a:b]=stats[:,0]
        for wi in selected:
            values=obs[:,wanted[wi]-base]
            summary[a:b,wi,:11]=values[:,:11]
            summary[a:b,wi,11]=values[:,12]
    left=np.searchsorted(query,frame.begin);right=np.searchsorted(query,frame.end)
    add={"covered_s":np.maximum(0,covered[right]-covered[left])}
    for address in ADDR:
        col=np.searchsorted(wanted,frame[address])
        v=np.maximum(summary[right,col,:11]-summary[left,col,:11],0.)
        age=summary[right,col,11]
        span=(frame.end-frame.begin).to_numpy()/NS
        # Age is elapsed time to the latest observed visit, not a float64 UTC clock.
        recent=np.isfinite(age)&((age<span)|(v[:,0]>0))
        add[address+"_age_s"]=np.where(recent,(frame.gate_ns-frame.end)/NS+age,np.nan)
        for j,name in enumerate(FIELD):add[address+"_"+name]=v[:,j]
    f=pd.concat([frame[["gate_id","window"]],pd.DataFrame(add)],axis=1)
    tmp=dest.with_suffix(".partial");f.to_parquet(tmp,index=False);tmp.replace(dest)
    return dict(date=day,hash=sha256(dest),native_quote_sha256=d.source_sha256,queries=len(query),bins=bins)


def worker(args):return compute(*args)


def assemble(q,bydate,out,cfg):
    contrib=pd.concat([pd.read_parquet(out/"by_source"/(d+".parquet")) for d in sorted(bydate)],ignore_index=True)
    ag={k:("min" if k.endswith("_age_s") else "sum") for k in contrib if k not in ("gate_id","window")}
    g=contrib.groupby(["window","gate_id"]).agg(ag)
    rows=q.set_index("gate_id")[["entry_id","date","delay_s","side","gate_ns","stop_level"]].copy()
    fields={};sides=rows.side.to_numpy()
    for window,(look,off) in cfg["windows"].items():
        f=g.loc[window].reindex(rows.index);s=f.covered_s.fillna(0.).to_numpy()
        known=s>0
        fields[window+"_coverage"]=s/(look-off)
        for addr in ADDR:
            head=f"{addr}_{window}_"
            col=lambda name:f[addr+"_"+name].fillna(0.).to_numpy()
            pass_,reject=(np.where(sides==1,col(lo),col(hi)) for lo,hi in (
                ("pass_down","pass_up"),("reject_up","reject_down")))
            all_res=sum(col(k) for k in ("pass_up","pass_down","reject_up","reject_down"))
            def put(k,v):fields[head+k]=np.where(known,v,np.nan)
            put("occ_fraction",np.divide(col("mid_dwell_s"),s,out=np.zeros_like(s),where=known))
            put("side_dwell",sides*(col("bid_dwell_s")-col("ask_dwell_s"))/(col("bid_dwell_s")+col("ask_dwell_s")+1))
            put("log_arrivals_h",np.log1p(col("arrivals")*3600/np.maximum(s,1)))
            put("restart_log",np.log1p(col("present_at_restart")))
            put("jump_log",np.log1p(col("jump_over")))
            put("censor_log",np.log1p(col("censored")))
            put("resolved_log",np.log1p(all_res))
            put("directional_count",np.log1p(pass_+reject))
            put("reject_rate",np.divide(reject,pass_+reject,out=np.full_like(s,np.nan),where=pass_+reject>0))
            put("last_age_log",np.log1p(f[addr+"_age_s"].to_numpy()))
            put("observed_presence",(col("mid_dwell_s")>0)|(col("arrivals")>0)|(all_res>0))
    result=pd.concat([rows.reset_index(drop=True),pd.DataFrame(fields)],axis=1)
    result["stable_support"]=(result.near_coverage>=.9)&(result.prior_coverage>=.5)
    result["all_places_observed"]=np.logical_and.reduce([(result[addr+"_near_observed_presence"]==1)|
                                                (result[addr+"_prior_observed_presence"]==1) for addr in ADDR])
    result.to_parquet(out/"states.parquet",index=False,compression="zstd")
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();study,out=a.study,a.out
    cfg=json.loads((HERE/"stop_memory_protocol.json").read_text())
    cat=episodes._development_catalog()
    qs=gates(study);bydate=requests(qs,cat,cfg)
    identity=dict(cfg=cfg,code=sha256(Path(__file__)),engine=sha256(Path(memory.__file__)),
                  parent=sha256(study/"stop_v1/receipt.json"),delay=sha256(study/"stop_delay_v1/receipt.json"))
    (out/"by_source").mkdir(parents=True,exist_ok=True)
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=identity:
        raise ValueError("History study identity changed")
    write_json(out/"protocol.json",identity)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        records=list(ex.map(worker,[(d,r,out) for d,r in sorted(bydate.items())]))
    r=assemble(qs,bydate,out,cfg)
    write_json(out/"receipt.json",dict(status="MEMORY_READY",source_days=records,rows=len(r),
            stable_support=int(r.stable_support.sum()),hash=sha256(out/"states.parquet")))


if __name__=="__main__":main()
