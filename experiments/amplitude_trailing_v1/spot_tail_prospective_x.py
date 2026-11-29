"""Closed-bar features for the fixed mechanical spot signal, with no prospective outcome reader."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from numba import njit
import numpy as np
import pandas as pd

from . import spot_bars, spot_learn, spot_signal, spot_trend_risk
from .build import sha256, write_json


BASE_DIR=Path("research_results/amplitude_trailing_v1")
OUTPUT=BASE_DIR/"spot_tail_secondary_x_v1"
INPUTS=["timestamp_ms","open","high","low","close","tick_volume"]
CLOCK=spot_learn.UTC_FEATURES+spot_learn.SLOT_FEATURES
RISK_COLUMNS=spot_trend_risk.BASE+spot_trend_risk.LIFE+spot_trend_risk.CANDLE+CLOCK
RANK_GEOMETRY=(2,3,0,1,4,5)
RANK_TACTIC=(1,0,2,3,4,5)
SCALES=(12,24,48)


def raw_years():
    """Dispatch only 2022–25 OHLCV. Check the next line's ISO year before decoding any columns."""
    with ZipFile(spot_bars.SOURCE) as archive, archive.open("xauusd_m1_full.csv") as stream:
        header=stream.readline()
        current=None;buffer=None;digest=None
        for line in stream:
            y=int(line[:4])
            if y>2025:break
            if y<2022:continue
            if y!=current:
                if buffer is not None:
                    buffer.seek(0)
                    yield current,pd.read_csv(buffer,usecols=INPUTS),digest.hexdigest()
                buffer=io.BytesIO(header);buffer.seek(0,2);digest=hashlib.sha256(header);current=y
            buffer.write(line);digest.update(line)
        if buffer is not None:
            buffer.seek(0)
            yield current,pd.read_csv(buffer,usecols=INPUTS),digest.hexdigest()


def original_grid(raw):
    """The historical organizer schedules UTC weekdays spanning the available source date endpoints."""
    minutes=raw.timestamp_ms.to_numpy(dtype=np.int64)//60000
    if not np.all(np.diff(minutes)>0) or np.any(raw.timestamp_ms.to_numpy()%60000):
        raise ValueError("Nonmonotone or off-minute source")
    first,last=(minutes[[0,-1]]//1440)*1440
    day=np.arange(first,last+1,1440,dtype=np.int64)
    business=day[pd.to_datetime(day,unit="m",utc=True).weekday<5]
    return (business[:,None]+np.arange(15,1216,6,dtype=np.int64)).ravel()


def choose(sides):
    """Original deterministic priority among observed directional plans. OCO duplicates are excluded."""
    ordered=[g*18+t*3+r for g in RANK_GEOMETRY for t in RANK_TACTIC for r in (0,1)]
    allowed=sides[:,ordered]!=0
    choice=np.asarray(ordered,dtype=np.int16)[allowed.argmax(axis=1)]
    choice[~allowed.any(axis=1)]=-1
    return choice


@njit(cache=True)
def causal_components(bars,points,steps,arm,side,edges):
    n=len(arm)
    geometry=np.empty((n,16),np.float64);signal=np.empty((n,10),np.float64)
    observed=np.full((n,20),np.nan);near=np.zeros(n,np.bool_)
    for i in range(n):
        gi=arm[i]//18;ti=arm[i]%18//3;lb=(12,24,48)[gi//2];tilted=gi%2==1
        anchor=points[i];last=anchor+steps[i]-1;direction=side[i]
        hist=bars[anchor-lb:anchor]
        lo,hi,geom=spot_bars.zone(hist,tilted)
        if abs(edges[i,0]-lo)>1e-9 or abs(edges[i,1]-hi)>1e-9:raise ValueError("Gate geometry differs")
        geometry[i]=geom
        width=hi-lo;edge=lo if direction>0 else hi
        level=edge+direction*spot_bars.MENU[ti,0]*width
        o,h,l,c,v=bars[last]
        favorable,adverse=(h,l) if direction>0 else (l,h)
        prior=bars[last-1,3]
        baseline_volume=np.mean(bars[last-5:last,4])
        signal[i]=np.array([steps[i],direction*(prior-level)/width,direction*(level-adverse)/width,
                     direction*(c-level)/width,direction*(c-o)/width,direction*(favorable-o)/width,
                     direction*(o-adverse)/width,(h-l)/width,direction*(c-edge)/width,v/max(1.,baseline_volume)])
        if not np.isfinite(bars[anchor-11:anchor,:4]).all():continue
        atr=0.
        for j in range(anchor-10,anchor):
            top,bottom,previous=bars[j,1],bars[j,2],bars[j-1,3]
            atr+=max(top-bottom,abs(top-previous),abs(bottom-previous))*.10
        u=direction*(c-edge);soft=max(.25*width,.5*atr,.15);outer=max(.5*width,atr,.35)
        strong=max(width,2*atr,.80)
        observed[i,:8]=np.array([lo,hi,atr,u/width,soft/width,outer/width,outer/width,strong/width])
        observed[i,8:19]=spot_trend_risk.prior(hist,tilted,direction,lo,hi)
        observed[i,19]=width/max(.01,atr)
        near[i]=-soft<u<=.35*width
    return geometry,signal,observed,near


def project(bars,points,minutes,year):
    gate,sides,bounds=spot_signal.first_gate(bars,points)
    choice=choose(sides);rows=np.flatnonzero(choice>=0)
    if not np.array_equal(gate>0,choice>=0):raise ValueError("Directional signal mismatch")
    arms=choice[rows];gi=arms//18;tactic=(arms%18)//3;side=sides[rows,arms];step=gate[rows]
    geom,signal,extra,near=causal_components(bars,points[rows],step,arms,side,bounds[rows,gi])
    if not np.isfinite(geom).all() or not np.isfinite(signal).all():raise ValueError("Unknown source signal row")
    m=minutes[rows];event=m+step
    plan=np.column_stack([side,arms%3,np.asarray(SCALES)[gi//2],gi%2,spot_bars.MENU[tactic]])
    # The original signal tape stores this portion in float32. The extended wall features retain float64.
    frozen=pd.DataFrame(np.column_stack([geom,signal,plan]).astype("float32"),
                        columns=spot_bars.FEATURES+spot_signal.SIGNAL_COLS+spot_signal.PLAN_COLS)
    supplementary=pd.DataFrame(extra,columns=spot_trend_risk.EXTRA)
    clock=pd.DataFrame(spot_learn.timing(event),columns=CLOCK)
    states=pd.concat([pd.DataFrame(dict(minute=m,event=event,phase=spot_learn.phase(m),action=arms)),
                      frozen,supplementary,clock],axis=1)
    states["near_wall"]=near;states["risk"]=np.maximum(.2,.25*frozen.width.to_numpy())
    states["year"]=year;states["day"]=m//1440;states["period"]=np.digitize(event%1440,[360,600,840,1020])
    states["band"]=np.digitize(frozen.width,[.75,1.5,3.])
    states["month"]=pd.to_datetime(m,unit="m",utc=True).month
    if states.columns.duplicated().any() or not set(RISK_COLUMNS).issubset(states):raise ValueError("Incomplete or duplicate X")
    slots=pd.DataFrame(dict(minute=minutes,event=np.where(gate>0,minutes+gate,-1),phase=spot_learn.phase(minutes),
           action=choice,gate=gate,prefix_geometries=np.isfinite(bounds[:,:,0]).sum(axis=1).astype("int8"),
           source_signals=(sides!=0).sum(axis=1),distinct_actions=(sides.reshape(len(minutes),36,3)[:,:,:2]!=0).sum(axis=(1,2))))
    return states,slots


def check_comparison(left,right,columns,label):
    if len(left)!=len(right):raise ValueError(f"{label}: row count differs")
    maximum={}
    for name in columns:
        a=left[name].to_numpy();b=right[name].to_numpy()
        if not np.allclose(a,b,rtol=0.,atol=2e-9,equal_nan=True):
            raise ValueError(f"{label}: {name} differs, max={np.nanmax(abs(a-b))}")
        if np.issubdtype(a.dtype,np.number):
            finite=np.isfinite(a)&np.isfinite(b)
            maximum[name]=float(np.max(np.abs(a[finite].astype(float)-b[finite].astype(float)))) if finite.any() else 0.
    return dict(rows=len(left),fields=len(columns),max_abs_delta=max(maximum.values(),default=0.))


def development_parity(states,slots):
    # This bounded parity adapter alone may read an economic reference, exclusively from 2022.
    from .spot_trend_fit import load_year
    path=BASE_DIR/"spot_wall_risk_v1"
    ref=pd.read_parquet(path/"2022/states.parquet")
    panel=load_year(path,2022)
    reference_slots=pd.read_parquet(BASE_DIR/"spot_post_signal_v1/2022/slots.parquet")
    return dict(all_signal_states=check_comparison(states,ref,ref.columns,"2022 observed signal"),
        complete_schedule=check_comparison(slots,reference_slots,reference_slots.columns,"2022 signal calendar"),
        near_wall_fit_projection=check_comparison(states[states.near_wall].reset_index(drop=True),
                               panel,["minute","event","action","phase","risk","day","month","period","band",*RISK_COLUMNS],
                               "2022 model fit input"))


def prefix_challenge(bars,points,minutes,year,states,slots):
    # Strip all later OHLCV. For a first-bar trigger even its second observation is absent.
    checked=Counter()
    for group,rows in slots.groupby("gate").groups.items():
        ids=np.asarray(rows)
        probes=np.unique(ids[np.linspace(0,len(ids)-1,min(len(ids),9),dtype=int)])
        for j in probes:
            step=int(slots.gate.iloc[j]);last=points[j]+(step if step>0 else 2)
            truncated=bars[:last]
            one,schedule=project(truncated,points[j:j+1],minutes[j:j+1],year)
            check_comparison(schedule,slots.iloc[j:j+1],slots.columns,"truncated schedule")
            same=states[states.minute.eq(minutes[j])]
            check_comparison(one,same,states.columns,"truncated signal")
            checked[str(group)]+=1
    return dict(case_counts=dict(checked),case_total=sum(checked.values()))


def write_year(out,year,raw,digest):
    minutes=original_grid(raw);bars,points=spot_signal.align_bars(raw,minutes)
    states,slots=project(bars,points,minutes,year)
    prefix=prefix_challenge(bars,points,minutes,year,states,slots)
    parity=development_parity(states,slots) if year==2022 else None
    folder=out/str(year);folder.mkdir()
    for name,data in (("states",states),("slots",slots)):
        path=folder/(name+".parquet");tmp=path.with_suffix(".partial")
        data.to_parquet(tmp,index=False,compression="zstd");tmp.replace(path)
    note=dict(year=year,raw_rows=len(raw),raw_partition_sha256=digest,slots=len(slots),signals=len(states),
            near_wall=int(states.near_wall.sum()),gate_counts={str(k):int(v) for k,v in slots.gate.value_counts().items()},
            states_sha256=sha256(folder/"states.parquet"),slots_sha256=sha256(folder/"slots.parquet"),
            prefix_test=prefix,development_parity=parity)
    write_json(folder/"complete.json",note)
    print("projected",year,len(slots),len(states),note["near_wall"],flush=True)
    return note


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(source_sha256=sha256(Path(__file__)),years=[2022,2023,2024,2025],development_parity_year=2022,
                families=RISK_COLUMNS,source_file=str(spot_bars.SOURCE),member="xauusd_m1_full.csv",
                raw_columns=INPUTS,geometry_order=RANK_GEOMETRY,tactic_order=RANK_TACTIC,
                quote="Last completed bar at event-1, 1st/2nd signal from earlier fixed corridor. Missing evidence retained.",
                imports={p:sha256(Path(__file__).with_name(p+".py")) for p in ["spot_bars","spot_signal","spot_trend_risk","spot_learn"]})
    write_json(out/"protocol.json",protocol)
    years={}
    for year,raw,digest in raw_years():
        years[str(year)]=write_year(out,year,raw,digest)
    if sorted(years)!=["2022","2023","2024","2025"]:raise ValueError("Required annual source not exhausted")
    write_json(out/"complete.json",dict(status="CAUSAL_X_COMPLETE",evaluation_years=[2023,2024,2025],
            source=sha256(Path(__file__)),protocol_sha256=sha256(out/"protocol.json"),
            years={y:sha256(out/y/"complete.json") for y in years},outcome_reads_from_2023=[]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path,default=OUTPUT)
    run(parser.parse_args().out)
