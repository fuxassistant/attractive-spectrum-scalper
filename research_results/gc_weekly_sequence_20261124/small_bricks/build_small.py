"""Native small GC Renko entry clocks, their available packet histories, and two-sided labels."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
OLD = RUN.parent / "gc_session_trend_20261124"
sys.path.insert(0, str(RUN / "path"))
from teacher import archive, NS
from spectrum.features.renko import build_bricks

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

clock_features = module("small_gc_calendar", OLD / "features/build_features.py")
zones = module("small_gc_zones", RUN / "multiscale/build.py")
SCALES = [.5, 1., 1.5]
HISTORY = 12
LATENCY = 100_000_000
MIN = 60*NS
CHANNELS = ["side_direction","log_seconds","log_renko_bodies","side_progress_re","log_actual_path_usd",
            "log_volume","log_contracts_per_dollar","side_aggressor","side_early_aggressor","side_late_aggressor",
            "late_volume_share","side_early_progress_re","side_late_progress_re","observed"]
SIGNED = [0,3,7,8,9,11,12]
ZONE_NAMES = ["zone_forward_distance","zone_forward_log_reactions","zone_forward_log_age",
              "zone_behind_distance","zone_behind_log_reactions","zone_behind_log_age"]
STATIC = ["scale","confirmation","side","x_spread","spread_re","batch","stretch_re","run_log_seconds",
          "run_log_volume","run_log_contracts_per_dollar","run_aggressor","day_range_re","day_position",
          "day_progress_re","previous_day_range_re","previous_day_progress_re",
          *ZONE_NAMES, *["o_"+s+"_vwap_dist" for s in ["day","asia","london","america"]],
          *["o_"+s+"_coverage" for s in ["day","asia","london","america"]],
          *["c_"+s+"_"+f for s in ["asia","london","america"] for f in ["sin","cos","open"]]]
PICK = ["date","utc_date","symbol","epoch","segment_start","signal_ns","entry_ns","exit_ns","support_end_ns",
        "flip_ns","maturity_15_ns","label_available_ns","scale","family","side","mid","x_spread","priority",
        "seq_start_ns","seq_end_ns","entry_mid","exit_reason","session_bucket","confirmation","fixed_slot"]
LABELS = ["y_dir","y_reach","y_break","cash_follow","cash_invert"]


@njit(cache=True)
def offers(side, batch, confirm):
    # Locate exactly one first crossing of the requested count in each new sign run.
    n = len(side)
    ix = np.empty(n,np.int64)
    first = np.empty(n,np.int64)
    next_run = np.empty(n,np.int64)
    count = 0
    start = 0
    for i in range(1,n+1):
        if i < n and side[i] == side[start]:
            continue
        if start > 0:
            steps = 0
            for j in range(start,i):
                steps += batch[j]
                if steps >= confirm:
                    ix[count]=j
                    first[count]=start
                    next_run[count]=i
                    count+=1
                    break
        start=i
    return ix[:count], first[:count], next_run[:count]


@njit(cache=True)
def first_material(t,mid,fill,step,observed_end):
    direction = np.full(len(fill),np.nan)
    reached = np.full(len(fill),np.nan)
    known_at = np.full(len(fill),-1,np.int64)
    for row in range(len(fill)):
        f=fill[row]
        if f>observed_end:
            continue
        a=np.searchsorted(t,f,side="right")-1
        end=f+15*MIN
        b=np.searchsorted(t,end,side="right")
        for j in range(a+1,b):
            dx=mid[j]-mid[a]
            if dx>=2*step or dx<=-2*step:
                direction[row]=1 if dx>0 else -1
                reached[row]=1
                known_at[row]=t[j]
                break
        if known_at[row]<0 and end<=observed_end:
            reached[row]=0
            known_at[row]=end
    return direction,reached,known_at


@njit(cache=True)
def fixed(t, exits, free):
    keep=np.zeros(len(t),np.bool_)
    for i in range(len(t)):
        if t[i]>=free:
            keep[i]=True
            free=exits[i] if exits[i]>=0 else t[i]+901*NS
    return keep,free


def packet_state(df,scale):
    progress=df.progress_ticks*.1
    effort=df.volume.div(progress.abs().where(progress.ne(0)))
    return np.column_stack([df.direction,np.log1p(df.duration_s),np.log1p(df.batch_size),progress/scale,
            np.log1p(df.path_ticks*.1),np.log1p(df.volume),np.log1p(effort),df.imbalance,df.early_imbalance,
            df.late_imbalance,df.late_volume.div(df.volume.where(df.volume.gt(0))),
            df.early_progress_ticks*.1/scale,df.late_progress_ticks*.1/scale,np.ones(len(df))]).astype(np.float32)


def one_scale(t,bid,ask,mid,trades,admit,select,day,utc,sym,epoch,zero,high_before,low_before,scale,free):
    step=int(round(scale*NS))
    aligned=np.flatnonzero((mid-zero)%step==0)
    if not len(aligned):
        return []
    start=aligned[0]
    # All observations with changed top-of-book sides are preserved for cash.
    # A repeated midpoint can only affect elapsed support; preserve the last timestamp.
    changed=np.r_[True,np.diff(mid[start:])!=0]
    changed[-1]=True
    qt=t[start:][changed]
    qm=mid[start:][changed]
    df=build_bricks(qt,qm,*trades,step_nano=step).iloc[:-1]
    if len(df)<2:
        return []
    packet=df.end_ns.to_numpy()
    sides=df.direction.to_numpy()
    batch=df.batch_size.to_numpy()
    levels=np.rint(df.close_px.to_numpy()*NS).astype(np.int64)
    if not np.all(np.diff(packet)>0):
        raise ValueError("Two physical packets have the same publication.")
    state=packet_state(df,scale)
    qty=np.r_[0,df.volume.to_numpy().cumsum()]
    flow=np.r_[0,(df.buy.to_numpy()-df.sell.to_numpy()).cumsum()]
    hi=np.maximum.accumulate(mid)
    lo=np.minimum.accumulate(mid)
    result=[]
    for confirm in [2,3]:
        i,first,nxt=offers(sides,batch,confirm)
        if not len(i):
            continue
        signal=packet[i]
        j=admit[0].searchsorted(signal,"right")-1
        jn=j.clip(min=0)
        allowed=(j>=0)&(signal-admit[0][jn]<=2*NS)&admit[1][jn]&(admit[2][jn]==epoch)&(signal>=select)
        i,first,nxt=i[allowed],first[allowed],nxt[allowed]
        if not len(i):
            continue
        signal=packet[i]
        fill=signal+LATENCY
        flip=np.where(nxt<len(packet),packet[nxt.clip(max=len(packet)-1)],-1)
        deadline=fill+15*MIN
        by_flip=(flip>=0)&(flip<deadline)
        exit_at=np.where(by_flip,np.maximum(flip,fill),deadline)+LATENCY
        exit_at=np.where(exit_at<=t[-1],exit_at,-1)
        keep,free[(scale,confirm)]=fixed(signal,exit_at,free.get((scale,confirm),-1))
        i,first,signal,fill,flip,by_flip,exit_at=[v[keep] for v in [i,first,signal,fill,flip,by_flip,exit_at]]
        if not len(i):
            continue
        side=sides[i]
        k=t.searchsorted(signal)
        np.testing.assert_array_equal(t[k],signal)
        ai=t.searchsorted(fill,"right")-1
        bi=(t.searchsorted(exit_at,"right")-1).clip(min=0)
        long=np.where(exit_at>=0,(bid[bi]-ask[ai])/NS,np.nan)
        short=np.where(exit_at>=0,(bid[ai]-ask[bi])/NS,np.nan)
        event,hit,mtime=first_material(t,mid,fill,step,t[-1])
        one_dir=np.where(np.isfinite(event),event==side,np.nan)
        opening=np.where(fill<=t[-1],mid[ai]/NS,np.nan)
        history=i[:,None]+np.arange(1-HISTORY,1)
        current=history>=0
        seq=state[history.clip(min=0)].copy()
        seq[~current]=np.nan
        seq[:,:,SIGNED]*=side[:,None,None]
        seq[:,:,-1]=current
        assert np.all(seq[:,-1,0]==1)
        prefix=packet[history[:,0].clip(min=0)]
        zone=zones.historical_zones(packet,levels,sides,signal,mid[k],zero,step)
        zone[side<0]=zone[side<0][:,[3,4,5,0,1,2]]
        high=np.maximum(high_before,hi[k]); low=np.minimum(low_before,lo[k])
        run_qty=qty[i+1]-qty[first]
        pivot_mid=mid[t.searchsorted(packet[first-1])]
        delta=np.abs(mid[k]-pivot_mid)/NS
        frame=pd.DataFrame(dict(date=day,utc_date=utc,symbol=sym,epoch=epoch,segment_start=t[0],
            signal_ns=signal,entry_ns=fill,exit_ns=exit_at,support_end_ns=t[-1],flip_ns=flip,
            maturity_15_ns=mtime,label_available_ns=np.maximum(exit_at,mtime),scale=scale,family="trend"+str(confirm),
            side=side,mid=mid[k]/NS,x_spread=(ask[k]-bid[k])/NS,priority=2*(2-SCALES.index(scale))+(3-confirm) if scale in SCALES else -1,
            seq_start_ns=prefix,seq_end_ns=signal,entry_mid=opening,
            exit_reason=np.where(exit_at<0,"unknown",np.where(by_flip,"reverse","timer15")),confirmation=confirm,
            fixed_slot=True,spread_re=(ask[k]-bid[k])/step,batch=np.log1p(batch[i]),stretch_re=side*(mid[k]-levels[i])/step,
            run_log_seconds=np.log1p((signal-packet[first-1])/NS),run_log_volume=np.log1p(run_qty),
            run_log_contracts_per_dollar=np.log1p(np.divide(run_qty,delta,out=np.full(len(i),np.nan),where=delta>0)),
            run_aggressor=np.divide(side*(flow[i+1]-flow[first]),run_qty,out=np.full(len(i),np.nan),where=run_qty>0),
            day_range_re=(high-low)/step,day_position=side*(2*(mid[k]-low)/np.maximum(NS//10,high-low)-1),
            day_progress_re=side*(mid[k]-zero)/step,y_dir=one_dir,y_reach=hit,
            y_break=np.where(exit_at>=0,by_flip,np.nan),cash_follow=np.where(side==1,long,short),
            cash_invert=np.where(side==1,short,long)))
        for n,name in enumerate(ZONE_NAMES):
            frame[name]=zone[:,n]
        result.append((frame,seq))
    return result


def collect(day,cat,sessions,minutes,scales=SCALES,cutoff=None):
    low_ns,high_ns=archive.session_hours.session_bounds_ns(day)
    if cutoff is not None:
        high_ns=min(high_ns,int(cutoff)+1)
    frames=[];arrays=[];free={};range_before={};first_seen={}
    dates=pd.date_range(pd.Timestamp(low_ns,tz="UTC").normalize(),pd.Timestamp(high_ns-1,tz="UTC").normalize())
    for date in dates:
        utc=str(date.date())
        if utc not in cat:
            continue
        rec,tmeta=cat[utc];sel=rec["entry"]["selection"];sym=sel["symbol"]
        assert rec["key"]==tmeta["capture"] and sym==tmeta["symbol"]
        qtab=pq.read_table(Path(rec["market"])/"quotes.parquet",columns=archive.QCOL,
            filters=[("available_ns",">=",low_ns),("available_ns","<",high_ns)],use_threads=False)
        data={key:qtab[key].to_numpy() for key in archive.QCOL}
        if not len(data["available_ns"]):
            continue
        assert np.all(np.diff(data["available_ns"])>=0)
        keep=np.r_[np.diff(data["available_ns"])!=0,True]
        data={key:val[keep] for key,val in data.items()}
        admit=pd.read_parquet(Path(rec["features"])/"features.parquet",columns=["available_ns","entry_allowed","epoch"])
        admit=admit.sort_values("available_ns",kind="stable")
        ad=tuple(admit[key].to_numpy() for key in ["available_ns","entry_allowed","epoch"])
        tr=pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","side"],
            filters=[("ts_recv",">=",low_ns),("ts_recv","<",high_ns)],use_threads=False)
        tt,qty,ag=[tr[k].to_numpy() for k in tr.column_names]
        sides=np.select([ag==66,ag==65],[1,-1],0)
        for left,right in archive.runs(data):
            t=data["available_ns"][left:right];bid=data["bid_nano"][left:right];ask=data["ask_nano"][left:right]
            mid=(bid+ask)//2
            first_seen.setdefault(sym,mid[0])
            assert first_seen[sym]==sessions.loc[(day,sym),"zero"]
            zero=int(first_seen[sym]);epoch=int(data["epoch"][left])
            prev_hi,prev_lo=range_before.get(sym,(zero,zero))
            range_before[sym]=(max(prev_hi,int(mid.max())),min(prev_lo,int(mid.min())))
            al,ar=ad[0].searchsorted([t[0]-2*NS,t[-1]+1])
            if al==ar or not np.any(ad[1][al:ar] & (ad[2][al:ar]==epoch)):
                continue
            l,r=tt.searchsorted([t[0],t[-1]],side="right")
            trades=(tt[l:r],qty[l:r],sides[l:r])
            changed=np.r_[True,(np.diff(bid)!=0)|(np.diff(ask)!=0)]
            changed[-1]=True
            for scale in scales:
                for frame,seq in one_scale(t[changed],bid[changed],ask[changed],mid[changed],trades,ad,
                    int(sel["selection_available_ns"]),day,utc,sym,epoch,zero,prev_hi,prev_lo,scale,free):
                    frames.append(frame);arrays.append(seq)
    if not frames:
        return None
    data=pd.concat(frames,ignore_index=True)
    raw=np.concatenate(arrays)
    day_start,day_end=archive.session_hours.session_bounds_ns(day)
    candidate_dates={str(pd.Timestamp(x,tz="UTC").date()) for x in [day_start,day_end-1]}
    for sym,g in data.groupby("symbol"):
        b=minutes[(minutes.symbol==sym)&minutes.utc_date.isin(candidate_dates)]
        c=clock_features.context(g,b)
        for name in ["session_bucket",*[v for v in STATIC if v.startswith(("o_","c_"))]]:
            data.loc[g.index,name]=c[name].to_numpy()
        prev=(pd.Timestamp(day)-pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        if (prev,sym) in sessions.index:
            yesterday=sessions.loc[(prev,sym)]
            data.loc[g.index,"previous_day_range_re"]=(yesterday.high-yesterday.low)/g.scale
            data.loc[g.index,"previous_day_progress_re"]=g.side*(g.mid-yesterday.close)/g.scale
        else:
            data.loc[g.index,"previous_day_range_re"]=np.nan
            data.loc[g.index,"previous_day_progress_re"]=np.nan
    order=data.sort_values(["signal_ns","priority","scale","family"],kind="stable").index
    data=data.iloc[order].reset_index(drop=True);raw=raw[order]
    assert not data.duplicated(["scale","family","signal_ns"]).any()
    return data,raw


def sources():
    cat=archive.replay.source_catalog()
    old=OLD/"data"
    sessions=pd.read_csv(old/"sessions.csv").set_index(["date","symbol"])
    minutes=pd.read_parquet(OLD/"features/minutes.parquet")
    return cat,sessions,minutes


def write_day(day,result):
    dest=HERE/"days";dest.mkdir(exist_ok=True)
    f,h=result
    tmp=dest/(day+".staged.npz")
    np.savez_compressed(tmp,seq=h,static=f[STATIC].to_numpy(np.float32),**{n:f[n].to_numpy(np.float32) for n in LABELS})
    tmp.replace(dest/(day+".npz"))
    tmp=dest/(day+".part")
    f[PICK].to_parquet(tmp,index=False)
    tmp.replace(dest/(day+".parquet"))


def assemble(days,dest):
    dest.mkdir(exist_ok=True)
    keys=["seq","static",*LABELS]
    parts={k:[] for k in keys};frames=[]
    for day in days:
        stem=HERE/"days"/day
        if not stem.with_suffix(".parquet").exists():
            continue
        frames.append(pd.read_parquet(stem.with_suffix(".parquet")))
        with np.load(stem.with_suffix(".npz")) as pack:
            for key in keys: parts[key].append(pack[key])
    meta=pd.concat(frames,ignore_index=True)
    assert meta.signal_ns.is_monotonic_increasing
    meta["origin_id"]=np.arange(len(meta),dtype=np.int64)
    ts=meta.signal_ns.to_numpy()
    for _,base in meta.groupby(["scale","family"]):
        mask,_=fixed(base.signal_ns.to_numpy(),base.exit_ns.to_numpy(),-1)
        assert mask.all()
    fold_id=np.full(len(meta),-1,np.int16);folds=[]
    dates=pd.to_datetime(meta.date)
    for monday,g in meta.groupby(dates-pd.to_timedelta(dates.dt.weekday,unit="d")):
        if monday<pd.Timestamp("2025-11-01"):continue
        start=int(g.index[0]);stop=int(g.index[-1])+1;freeze=int(ts[start]-31*MIN)
        end=int(ts.searchsorted(freeze,"right"))
        assert meta.label_available_ns.iloc[:end].max()<ts[start]
        w=dict(fold_id=len(folds),test_start=str(monday.date()),test_end=str((monday+pd.Timedelta(days=6)).date()),
               train_stop=end,test_start_idx=start,test_stop=stop,train_end_ns=freeze,n_train=end,n_test=stop-start)
        fold_id[start:stop]=w["fold_id"];folds.append(w)
    meta["fold_id"]=fold_id
    arr={k:np.concatenate(v) for k,v in parts.items()}
    arr["origin_id"]=meta.origin_id.to_numpy()
    # Explicit receipt used by the neural trainer for feature names, shapes, side conventions and splits.
    schema=dict(channels=CHANNELS,static_names=STATIC,scales=SCALES,length=HISTORY,dollar_barrier="2*scale",
                array_shapes={k:list(v.shape) for k,v in arr.items()},amount_unit="USD per oz",
                direction="1 follow conditional first 2*scale touch before 15m; 0 invert; NaN undefined",
                sample_universe="fixed per mechanic; independent of learned decisions",commission=0,latency_ns=LATENCY)
    np.savez_compressed(dest/"arrays.staged.npz",**arr);(dest/"arrays.staged.npz").replace(dest/"arrays.npz")
    temp=dest/"meta.part";meta.to_parquet(temp,index=False);temp.replace(dest/"meta.parquet")
    (dest/"schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    (dest/"folds.json").write_text(json.dumps(folds,indent=2),encoding="utf-8")
    print("published",dest.name,len(meta),len(folds),flush=True)


def main():
    opt=argparse.ArgumentParser()
    opt.add_argument("--end",default="2026-09-01")
    args=opt.parse_args()
    cat,sessions,minutes=sources()
    dates=sorted(d for d in sessions.index.get_level_values("date").unique() if d<=args.end)
    clock=time.monotonic()
    with threadpool_limits(1):
        for i,d in enumerate(dates):
            if not (HERE/"days"/(d+".parquet")).exists():
                result=collect(d,cat,sessions,minutes)
                if result is not None: write_day(d,result)
            if d=="2025-11-21" and not (HERE/"initial"/"folds.json").exists():
                assemble(dates[:i+1],HERE/"initial")
            if (i+1)%20==0:print("days",i+1,"/",len(dates),round(time.monotonic()-clock,1),flush=True)
    assemble(dates,HERE if args.end=="2026-09-01" else HERE/"partial")


if __name__=="__main__":main()
