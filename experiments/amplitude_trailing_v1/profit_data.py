"""Study the first observable profitable state of a live position on native quotes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1 import kernel as native
from experiments.amplitude_oracle_v1.run import sha256
from . import kernel

HERE = Path(__file__).resolve().parent
NS = 1_000_000_000
FLOW = ["imbalance_l1","trade_buy_5s","trade_sell_5s","trade_unknown_5s","add_bid_5s",
        "add_ask_5s","remove_bid_5s","remove_ask_5s","matched_fill_remove_bid_5s",
        "matched_fill_remove_ask_5s","depth_bid_4","depth_ask_4","trade_buy_30s","trade_sell_30s"]


@njit(cache=True)
def first_profit(t,bid,ask,start,entry,side,stop,target,risk,fee,threshold,hold_s):
    """Examine only quotes up to the first live trigger; tie at a raw time uses final quote."""
    i=np.searchsorted(t,start,side="right")-1
    limit=start+hold_s*NS
    clock=start
    worst=0.
    while i>=0 and clock<limit:
        mark=bid[i] if side==1 else ask[i]
        signed=(mark-entry)*side
        worst=max(worst,-signed)
        if side*(mark-stop)<=0 or side*(mark-target)>=0:
            return -1,0.,0.
        if signed-fee>=threshold*risk:
            return clock,signed-fee,worst
        if i+1>=len(t):
            return -1,0.,0.
        clock=t[i+1]
        i=np.searchsorted(t,clock,side="right")-1
    return -1,0.,0.


def source_flow(date):
    info=episodes._development_catalog()[date]
    p=episodes.ROOT/info["features"]/"features.parquet"
    cols=["available_ns","epoch","admissible"]+[c for f in FLOW for c in (f,f+"__known")]
    f=pq.read_table(p,columns=cols).to_pandas().sort_values("available_ns",kind="stable")
    vals=f[FLOW].to_numpy(dtype=float,copy=True)
    for j,col in enumerate(FLOW):
        vals[~f[col+"__known"].to_numpy(bool),j]=np.nan
    return f.available_ns.to_numpy(), f.epoch.to_numpy(), f.admissible.to_numpy(bool), vals


def flow_at(clock,epoch,side,source):
    times,epochs,admitted,vals=source
    i=np.searchsorted(times,clock,side="right")-1
    values=np.full(len(FLOW),np.nan)
    if i>=0 and epochs[i]==epoch and admitted[i] and 0<=clock-times[i]<=2*NS:
        values=vals[i]
    imb,buy,sell,unknown,ab,aa,rb,ra,fb,fa,db,da,b30,s30=values
    def ratio(x,y):
        return (x-y)/(x+y+1)
    return dict(book_imb=side*imb,flow_5=side*ratio(buy,sell),flow_30=side*ratio(b30,s30),
                flow_activity=np.log1p(buy+sell),flow_unknown=unknown/(buy+sell+unknown+1),
                book_depth=side*ratio(db,da),book_size=np.log1p(db+da),
                book_add=side*ratio(ab,aa),book_remove=side*ratio(rb,ra),
                book_matched=side*ratio(fb,fa))


def strip(clock,segstart,day,side,risk):
    times=clock-NS*np.arange(0,31,dtype="int64")
    ix=np.searchsorted(day.t_ns,times,side="right")-1
    ok=(ix>=segstart)&(times-day.t_ns[np.maximum(ix,0)]<=5*NS)
    ix=np.maximum(ix,0)
    mid=.5*(day.bid[ix]+day.ask[ix])
    mid=np.where(ok,mid,np.nan)
    change=side*(mid[0]-mid)/risk
    result={f"path_{s}s":change[s] for s in [1,3,5,10,20,30]}
    result.update(path_abs_10s=np.abs(np.diff(mid[:11])).sum()/risk,
                  path_abs_30s=np.abs(np.diff(mid)).sum()/risk,
                  path_spread=(day.ask[ix[0]]-day.bid[ix[0]])/risk)
    return result


def params_for(o,cfg):
    rows=[]
    for side in cfg["sides"]:
        edge=o.lower if side==1 else o.upper
        def tick(v):
            return round(np.rint(v/cfg["tick"])*cfg["tick"],8)
        price=tick(edge+side*cfg["entry_fraction"]*o.width)
        stop=tick(edge-side*cfg["stop_fraction"]*o.width)
        stop=round(min(stop,tick(edge)-.1) if side==1 else max(stop,tick(edge)+.1),8)
        for fraction in cfg["target_fractions"]:
            rows.append((side,price,max(.1,tick(.12*o.width)),tick(edge+side*fraction*o.width),
                         stop,540,0,0))
    return np.asarray(rows,dtype=float)


def day_job(args):
    date,folder,cfg=args
    dest=folder/(date+".parquet")
    if dest.exists():
        return date
    day=episodes.load_native(date)
    source=source_flow(date)
    origins=episodes.make_origins(day,tuple(cfg["scales_s"]),cfg["stride_s"],cfg["grid_start"],cfg["grid_end"])
    changes=np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1
    starts=np.r_[0,changes]
    ends=np.r_[changes,len(day.segment)]
    variants=np.asarray([[0,0,*v[1:]] for v in cfg["treatments"]],dtype=float)
    names=[v[0] for v in cfg["treatments"]]
    rows=[]
    for o in origins[origins.eligible & (origins.width>=.50)].itertuples(index=False):
        k=np.searchsorted(ends,o.quote_index,side="right")
        lo=o.quote_index
        hi=min(ends[k],np.searchsorted(day.t_ns,o.decision_ns+667*NS,side="right"))
        tape=day.t_ns[lo:hi],day.bid[lo:hi],day.ask[lo:hi]
        params=params_for(o,cfg)
        base=native.run_plans(*tape,o.decision_ns,params,120,100,.30,5)
        risk=max(.50,.25*o.width)
        for j,(plan,res) in enumerate(zip(params,base)):
            side=int(plan[0])
            frac=cfg["target_fractions"][j%len(cfg["target_fractions"])]
            row=dict(date=date,origin_ns=o.decision_ns,scale_s=o.scale_s,side=side,target_frac=frac,
                     width=o.width,risk=risk,relative_position=o.position_frac if side==1 else 1-o.position_frac,
                     spread=o.spread,iterations=o.iterations,center_crossings=o.center_crossings,
                     center_shift=o.center_shift_frac*side,width_change=o.width_change_frac,
                     outside=o.outside_fraction,path_efficiency=o.path_efficiency,status=int(res[0]),
                     setup_px=plan[1],stop_px=plan[4],target_px=plan[3],gate_ns=-1,
                     fill_offset=-1,entry_price=res[7],net_hard=res[3],dd_hard=res[6],mae_hard=res[4])
            if np.isfinite(res[9]):
                offset=int(res[9])
                arrival=o.decision_ns+offset
                row["fill_offset"]=offset
                gate,net,worst=first_profit(*tape,arrival,res[7],side,plan[4],plan[3],risk,.3,.25,540)
                if gate>=0:
                    row.update(gate_ns=gate,live_age=(gate-arrival)/NS,entry_delay=offset/NS,
                               live_net_r=net/risk,live_adverse_r=worst/risk,
                               target_left_r=(side*(plan[3]-res[7])-.3-net)/risk)
                    row.update(flow_at(gate,day.epoch[o.quote_index],side,source))
                    row.update(strip(gate,starts[k],day,side,risk))
                    variants_out=kernel.run_exits(*tape,int(o.decision_ns),offset,side,res[7],plan[3],plan[4],
                                                  540,risk,variants,100,.3,5)
                    if not np.allclose(variants_out[0,:12],res,atol=1e-7,equal_nan=True,rtol=0):
                        raise AssertionError("Baseline changed")
                    for name,y in zip(names,variants_out):
                        row["net_"+name]=y[3]
                        row["dd_"+name]=y[6]
                        row["mae_"+name]=y[4]
                        row["reason_"+name]=int(y[11])
                        row["hold_"+name]=y[2]
                        if np.isfinite(y[13]) and y[13]>=0 and o.decision_ns+y[13]<gate:
                            raise AssertionError("Treatment before observed gate")
            rows.append(row)
    frame=pd.DataFrame.from_records(rows)
    temp=dest.with_suffix(".partial")
    frame.to_parquet(temp,index=False,compression="zstd")
    temp.replace(dest)
    return date


def build(out,workers):
    cfg=json.loads((HERE/"profit_protocol.json").read_text())
    dates=episodes.development_days()
    protocol={"config":cfg,"dates":dates,"files":{n:sha256(HERE/n) for n in
              ("profit_data.py","kernel.py","../amplitude_oracle_v1/kernel.py","../amplitude_oracle_v1/episodes.py")}}
    out.mkdir(parents=True,exist_ok=True)
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError("Changed run identity")
    p.write_text(json.dumps(protocol,indent=2),encoding="utf8")
    days=out/"days"
    days.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,date in enumerate(pool.map(day_job,[(d,days,cfg) for d in dates])):
            if i%5==0 or i==len(dates)-1:
                print(i+1,len(dates),date,flush=True)
    (out/"complete.json").write_text(json.dumps({d:sha256(days/(d+".parquet")) for d in dates},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    arg=parser.parse_args()
    build(arg.out,arg.workers)
