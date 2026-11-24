"""Paired XAUUSD M1 position management on closes, with fills at subsequent opens.

A row is indexed by its opening UTC Unix minute. A close becomes observable
immediately before the next minute's open. Recorded OHLC are price references,
and the supplied one-roundtrip cost substitutes for unobserved transaction costs.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit


HARD,MODERATE,TIGHT=range(3)
POLICIES=("hard","moderate","tight")
WIDTH_R=(0.,.75,.35)
GATE_NET_R=.25
TICK=.01
DEFAULT_COST=.50
MAX_HOLD=9
NO_GATE,REACHED,UNKNOWN=0,1,2
GATE_STATUS={0:"no_live_gate",1:"reached",2:"unknown"}
POSITION_STATUS={1:"closed",2:"unknown"}
TARGET,HARD_STOP,TRAIL_STOP,TIMEOUT,GAP_BEFORE_FILL,GAP_AFTER_FILL=range(6)
REASONS=("target","hard_stop","trailing_stop","timeout","gap_before_fill","gap_after_fill")
PROTECTION_FEATURES=["age_min","remaining_min","net_r","close_peak_net_r","open_close_mae_r",
                     "open_close_giveback_r","target_left_r","stop_distance_r","body_r","range_r","close_step_r","volume_ratio"]
GATE_NUM=["gate_status","gate_minute","entry_price",*PROTECTION_FEATURES]
MONEY=["status","filled","entry_price","exit_price","hold_min","gross","net","mae","giveback",
       "amendments","rejections","requests","reason_code","exit_minute","last_stop","mae_intrabar",
       "intrabar_dd_lower","intrabar_dd_upper","first_amend_minute","exit_signal_minute","confirmed_fees"]
BAR_COLS=["open","high","low","close","tick_volume"]
INPUT_COLS=["event_id","fill_minute","side","stop_price","target_price","risk_unit"]


@dataclass
class ExecutionBatch:
    decisions: pd.DataFrame
    ledger: pd.DataFrame


@njit(cache=True)
def _valid_close(bar):
    o,h,l,c=bar[:4]
    return (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)
            and l>0 and h>=max(o,c) and l<=min(o,c))


@njit(cache=True)
def _open_at(bars,i):
    if i<0 or i>=len(bars):return np.nan
    price=bars[i,0]
    return price if np.isfinite(price) and price>0 else np.nan


@njit(cache=True)
def _gate(bars,start,minute,side,stop,target,risk,hold,cost):
    result=np.full(15,np.nan)
    result[0]=UNKNOWN;result[1]=-1
    paid=_open_at(bars,start)
    if not np.isfinite(paid):return result
    result[2]=paid
    peak=0.;mae=0.;dd=0.;close_peak=-np.inf;previous=paid
    for offset in range(hold):
        j=start+offset
        if not np.isfinite(_open_at(bars,j)) or not _valid_close(bars[j]):return result
        o,h,l,c,v=bars[j]
        for mark in (o,c):
            gross=side*(mark-paid);peak=max(peak,gross)
            mae=max(mae,-gross);dd=max(dd,peak-gross)
        gross=side*(c-paid);close_peak=max(close_peak,gross)
        age=offset+1
        if side*(c-stop)<=0 or side*(c-target)>=0 or age>=hold:
            result[0]=NO_GATE
            return result
        if gross-cost+1e-10>=GATE_NET_R*risk:
            baseline=np.nan
            if j>=5:
                vol=bars[j-5:j,4]
                if np.isfinite(vol).all() and np.isfinite(v):baseline=v/max(1.,np.mean(vol))
            result[0]=REACHED;result[1]=minute+age
            result[3:]=np.array([age,hold-age,(gross-cost)/risk,(close_peak-cost)/risk,mae/risk,dd/risk,
                side*(target-c)/risk,side*(c-stop)/risk,side*(c-o)/risk,(h-l)/risk,side*(c-previous)/risk,baseline])
            return result
        previous=c
    return result


@njit(cache=True)
def _exit(bars,start,minute,side,stop,target,risk,hold,cost,gate_minute,policy):
    record=np.full(21,np.nan)
    record[0]=UNKNOWN;record[1]=0.;record[9:12]=0.;record[12]=GAP_BEFORE_FILL
    record[13]=-1;record[18]=-1;record[19]=-1
    paid=_open_at(bars,start)
    if not np.isfinite(paid):return record
    record[1]=1.;record[2]=paid;record[12]=GAP_AFTER_FILL
    incumbent=side*stop;target_signed=side*target;active=policy!=HARD and gate_minute>=0
    pending=np.nan;liquidate=-1;peak=mae=dd=0.;close_peak=-np.inf
    extreme_peak=extreme_mae=dd_lo=dd_hi=0.
    for k in range(hold+1):
        j=start+k;wall=minute+k
        price=_open_at(bars,j)
        if not np.isfinite(price):return record
        signed=side*price;gross=side*(price-paid)
        peak=max(peak,gross);mae=max(mae,-gross);dd=max(dd,peak-gross)
        extreme_peak=max(extreme_peak,gross);extreme_mae=max(extreme_mae,-gross)
        dd_lo=max(dd_lo,extreme_peak-gross);dd_hi=max(dd_hi,extreme_peak-gross)
        if liquidate>=0 or k==hold:
            reason=liquidate if liquidate>=0 else TIMEOUT
            record[0]=1.;record[3:9]=np.array([price,k,gross,gross-cost,mae,dd])
            record[12]=reason;record[13]=wall;record[14]=side*incumbent
            record[15:18]=np.array([extreme_mae,dd_lo,dd_hi]);record[20]=cost
            return record
        if np.isfinite(pending):
            if signed-pending>=TICK-1e-9 and pending>incumbent+1e-9:
                incumbent=pending;record[9]+=1
                if record[18]<0:record[18]=wall
            else:record[10]+=1
            pending=np.nan
        bar=bars[j]
        if not _valid_close(bar):return record
        o,h,l,c,v=bar
        signed_close=side*c;gross=side*(c-paid)
        low=min(side*(h-paid),side*(l-paid));high=max(side*(h-paid),side*(l-paid))
        # Once held through a bar, its high/low bound liquidation excursion.
        # Either order of extremes is feasible before the observed close.
        extreme_mae=max(extreme_mae,-low)
        dd_lo=max(dd_lo,extreme_peak-low,high-gross)
        dd_hi=max(dd_hi,max(extreme_peak,high)-low)
        extreme_peak=max(extreme_peak,high)
        peak=max(peak,gross);mae=max(mae,-gross);dd=max(dd,peak-gross)
        close_peak=max(close_peak,gross)
        if signed_close>=target_signed:liquidate=TARGET
        elif signed_close<=incumbent+(1e-9 if record[9]>0 else 0.):
            liquidate=TRAIL_STOP if record[9]>0 else HARD_STOP
        if liquidate>=0:
            record[19]=wall+1
        elif active and wall+1>=gate_minute and k+1<hold:
            candidate=np.floor((side*paid+close_peak-WIDTH_R[policy]*risk)/TICK+1e-8)*TICK
            if candidate>incumbent+1e-9 and signed_close-candidate>=TICK-1e-9:
                pending=candidate;record[11]+=1
    return record


@njit(cache=True)
def _project_arrays(bars,first,minutes,sides,stops,targets,risks,holds,cost):
    gates=np.empty((len(minutes),15),np.float64)
    for i,m in enumerate(minutes):gates[i]=_gate(bars,m-first,m,sides[i],stops[i],targets[i],risks[i],holds[i],cost)
    return gates


@njit(cache=True)
def _score_arrays(bars,first,minutes,sides,stops,targets,risks,holds,cost,gate_minutes):
    ledger=np.empty((len(minutes),3,21),np.float64)
    for i,m in enumerate(minutes):
        for action in range(3):
            ledger[i,action]=_exit(bars,m-first,m,sides[i],stops[i],targets[i],risks[i],holds[i],cost,gate_minutes[i],action)
    return ledger


def _inputs(bars,events,cost,max_hold):
    if not np.isfinite(cost) or cost<0:raise ValueError("Round-trip cost must be finite and nonnegative")
    if not isinstance(max_hold,(int,np.integer)) or not 1<=max_hold<=MAX_HOLD:raise ValueError("Position budget is 1–9 minutes")
    for key in INPUT_COLS:
        if key not in events:raise ValueError("Missing event field "+key)
    if events.event_id.isna().any() or events.event_id.duplicated().any():raise ValueError("Duplicate or absent event_id")
    if len(bars):
        stamps=bars.minute.to_numpy()
        if not np.isfinite(stamps).all() or np.any(stamps!=stamps.astype("int64")) or np.any(np.diff(stamps)<=0):
            raise ValueError("Bar minutes must be unique sorted UTC minute integers")
        axis=stamps.astype("int64");first=int(axis[0]);grid=np.full((int(axis[-1]-first)+1,5),np.nan)
        grid[axis-first]=bars[BAR_COLS].to_numpy(dtype=float)
    else:first=0;grid=np.empty((0,5),float)
    m=events.fill_minute.to_numpy();dirs=events.side.to_numpy()
    if not np.isfinite(m).all() or np.any(m!=m.astype("int64")) or not np.isin(dirs,[-1,1]).all():
        raise ValueError("Invalid fill minute or side")
    if "decision_minute" in events and not np.array_equal(events.decision_minute,m):
        raise ValueError("Expected signal close and next open at the same minute boundary")
    if "signal_bar_minute" in events and not np.array_equal(events.signal_bar_minute.to_numpy()+1,m):
        raise ValueError("Cannot backfill a missing next opening")
    s=events.stop_price.to_numpy(dtype=float);t=events.target_price.to_numpy(dtype=float);r=events.risk_unit.to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([s,t,r])).all() or np.any(r<=0) or np.any(np.minimum(s,t)<=0) or np.any(dirs*(t-s)<=0):
        raise ValueError("Invalid predetermined prices or risk")
    h=events.hold_min.to_numpy() if "hold_min" in events else np.full(len(events),max_hold,dtype=int)
    if not np.isfinite(h).all() or np.any(h!=h.astype("int64")) or np.any((h<1)|(h>max_hold)):raise ValueError("Invalid per-entry hold")
    return grid,first,m.astype("int64"),dirs.astype("int64"),s,t,r,h.astype("int64"),float(cost)


def _decisions(events,arrays):
    gates=_project_arrays(*arrays)
    d=pd.DataFrame(gates,columns=GATE_NUM)
    d["gate_status"]=d.gate_status.astype("int8");d["gate_minute"]=d.gate_minute.astype("int64")
    d.insert(0,"event_id",events.event_id.to_numpy());d["side"]=arrays[3]
    d["entry_minute"]=np.where(d.entry_price.notna(),arrays[2],-1)
    d["risk_unit"]=arrays[6];d["cost_assumption"]=arrays[-1]
    return d


def project_decisions(bars,events,cost=DEFAULT_COST,max_hold=MAX_HOLD):
    """Materialize only post-fill action-time states, stopping exactly at the first eligible close."""
    return _decisions(events,_inputs(bars,events,cost,max_hold))


def _ledger(events,args,decisions):
    cost=args[-1]
    if not np.array_equal(events.event_id,decisions.event_id):raise ValueError("Gate choices belong to different events")
    if not np.allclose(decisions.cost_assumption,cost,rtol=0,atol=0):raise ValueError("Gate cost changed")
    when=decisions.gate_minute.to_numpy();live=decisions.gate_status.eq(REACHED).to_numpy()
    if np.any(live&((when<=args[2])|(when>=args[2]+args[7]))) or np.any(~live&(when!=-1)):
        raise ValueError("Gate timing outside the position decision window")
    raw=_score_arrays(*args,decisions.gate_minute.to_numpy()).reshape(-1,len(MONEY))
    out=pd.DataFrame(raw,columns=MONEY)
    repeat=lambda col:np.repeat(decisions[col].to_numpy(),3)
    out.insert(0,"event_id",repeat("event_id"));out.insert(1,"action",np.tile(np.arange(3,dtype="int8"),len(events)))
    out["arm"]=out.action;out["protection"]=pd.Categorical.from_codes(out.action,categories=POLICIES)
    out["status"]=out.status.astype("int8");out["filled"]=out.filled.astype(bool)
    out["reason"]=pd.Categorical.from_codes(out.reason_code.astype("int8"),categories=REASONS)
    for col in ("amendments","rejections","requests","reason_code","exit_minute","first_amend_minute","exit_signal_minute"):
        out[col]=out[col].astype("int64")
    for col in ("gate_status","gate_minute","side","risk_unit","entry_minute"):out[col]=repeat(col)
    out["fill_minute"]=out.entry_minute
    out["planned_fill_minute"]=np.repeat(args[2],3)
    out["fee"]=out.confirmed_fees;out["cost_assumption"]=cost
    r=out.risk_unit;known=out.status.eq(1)
    out["strict"]=(out.net.ge(.5*r-1e-8)&out.mae.le(.75*r+1e-8)&out.giveback.le(r+1e-8)).astype("boolean").where(known)
    out["favorable"]=(out.net.gt(1e-8)&out.mae.le(1.5*r+1e-8)&out.giveback.le(2*r+1e-8)).astype("boolean").where(known)
    return out


def simulate_events(bars,events,cost=DEFAULT_COST,max_hold=MAX_HOLD):
    """Generate three independently priced counterfactuals from the same unmodified entry and gate."""
    args=_inputs(bars,events,cost,max_hold);decisions=_decisions(events,args)
    return ExecutionBatch(decisions,_ledger(events,args,decisions))


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def json_save(dst,data):
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8");tmp.replace(dst)


def parquet_save(dst,frame):
    tmp=dst.with_suffix(".partial")
    frame.to_parquet(tmp,index=False,compression="zstd");tmp.replace(dst)


def read_input(folder,selection=None):
    import pyarrow.parquet as pq
    src=Path(folder)
    bars=pd.read_parquet(src/"bars.parquet",columns=["minute",*BAR_COLS])
    path=src/"events.parquet";names=pq.read_schema(path).names
    fields=INPUT_COLS+[k for k in ("hold_min","decision_minute","signal_bar_minute") if k in names]
    events=pd.read_parquet(path,columns=fields)
    if selection:
        ids=pd.read_parquet(selection,columns=["event_id"]).event_id
        ids=ids[ids.notna()&ids.ge(0)].unique()
        if not set(ids)<=set(events.event_id):raise ValueError("Selection includes an unknown event")
        events=events[events.event_id.isin(ids)].reset_index(drop=True)
    identity=dict(bars=sha(src/"bars.parquet"),events=sha(path),selection=sha(selection) if selection else None)
    source_receipt=src/"complete.json"
    if source_receipt.exists():
        saved=json.loads(source_receipt.read_text()).get("hashes",{})
        for key in ("bars","events"):
            if key in saved and saved[key]!=identity[key]:raise ValueError("Source bytes differ for "+key)
    return bars,events,identity


def identity(cost):
    return dict(source=sha(Path(__file__)),cost_assumption=float(cost),horizon_cap_min=9,
             trigger_net_r=GATE_NET_R,widths_r=list(WIDTH_R),tick=TICK,
             features=PROTECTION_FEATURES,gate_status=GATE_STATUS,position_status=POSITION_STATUS,
             execution="Observe completed close, first next opening only. No subsequent-bar crossing repairs a missing observation.",
             shape="Original stop/target take precedence. Single irreversible choice at first eligible close; "
                   "if trailed, the closed-profit peak proposes a monotone cent stop for the next open. "
                   "The prior stop survives an infeasible amendment. Stops and target trigger at close; market exits pay next open.",
             risk="Gross adverse movement and peak-to-trough drawdown use entry/held opens/held closes/exit open. "
                  "Intrabar MAE and admissible drawdown bounds are separate. Unknown cash/fees/grades stay null.")


def project_folder(src,out,cost=DEFAULT_COST,selection=None):
    """Standalone X projection. This path never calls position accounting or opens an outcome file."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/"gate_seal.json").exists():raise FileExistsError("Gate projection already sealed")
    bars,events,inp=read_input(src,selection)
    decisions=project_decisions(bars,events,cost)
    parquet_save(out/"decisions.parquet",decisions)
    record=dict(input=inp,contract=identity(cost),events=len(decisions),reached=int(decisions.gate_status.eq(REACHED).sum()),
                states=sha(out/"decisions.parquet"),future_outcome_files_read=[])
    json_save(out/"gate_seal.json",record)
    return record


def score_folder(src,out,choice_seal,cost=DEFAULT_COST,selection=None):
    """Realize the priced paths only after a separate artifact for the chosen protections exists."""
    out=Path(out);seal_path=Path(choice_seal)
    if not seal_path.is_file() or not seal_path.stat().st_size:raise ValueError("Missing frozen protection choices")
    if (out/"score_receipt.json").exists():raise FileExistsError("Already scored")
    gates=json.loads((out/"gate_seal.json").read_text())
    bars,events,inp=read_input(src,selection)
    if inp!=gates["input"] or gates["contract"]["source"]!=sha(Path(__file__)) or gates["states"]!=sha(out/"decisions.parquet"):
        raise ValueError("Gate projection or input changed after its seal")
    decisions=pd.read_parquet(out/"decisions.parquet")
    ledger=_ledger(events,_inputs(bars,events,cost,MAX_HOLD),decisions)
    parquet_save(out/"ledger.parquet",ledger)
    json_save(out/"score_receipt.json",dict(choices_receipt=sha(seal_path),gate_seal=sha(out/"gate_seal.json"),
                 ledger=sha(out/"ledger.parquet"),rows=len(ledger),cost_assumption=cost))


def _dev_year(src,out,year,cost):
    folder=src/str(year);dest=out/str(year);dest.mkdir(parents=True,exist_ok=True)
    source_receipt=sha(folder/"complete.json");receipt=dest/"complete.json"
    if receipt.exists():
        rec=json.loads(receipt.read_text())
        if (rec["source_receipt"]!=source_receipt or rec["code"]!=sha(Path(__file__)) or
                rec["states_sha256"]!=sha(dest/"decisions.parquet") or rec["ledger_sha256"]!=sha(dest/"ledger.parquet")):
            raise ValueError("Completed source or annual execution changed")
        return rec
    bars,events,inp=read_input(folder)
    if len(bars) and not np.all(pd.to_datetime(bars.minute,unit="m",utc=True).dt.year==year):
        raise ValueError("Unexpected development-year bar dates")
    result=simulate_events(bars,events,cost);d=result.decisions;l=result.ledger
    parquet_save(dest/"decisions.parquet",d);parquet_save(dest/"ledger.parquet",l)
    rec=dict(year=year,code=sha(Path(__file__)),input=inp,source_receipt=source_receipt,cost_assumption=cost,
             events=len(d),n_gate=int(d.gate_status.eq(1).sum()),gate_unknown=int(d.gate_status.eq(2).sum()),
             n_filled=int(d.entry_price.notna().sum()),rows=len(l),states_sha256=sha(dest/"decisions.parquet"),
             ledger_sha256=sha(dest/"ledger.parquet"))
    json_save(receipt,rec);print("development execution",year,len(d),rec["n_gate"],flush=True)
    return rec


def development(src,out,years,cost=DEFAULT_COST,wait=False):
    src=Path(src);out=Path(out);out.mkdir(exist_ok=True,parents=True);years=list(years)
    if not years or len(set(years))!=len(years) or min(years)<2012 or max(years)>2025:
        raise ValueError("Development years are limited to 2012–2025")
    protocol=out/"protocol.json";cfg=identity(cost)
    if protocol.exists():
        if json.loads(protocol.read_text())!=json.loads(json.dumps(cfg)):raise ValueError("Development contract changed")
    else:json_save(protocol,cfg)
    records={}
    for year in years:
        done=src/str(year)/"complete.json"
        while wait and not done.is_file():time.sleep(5)
        if not done.is_file():raise FileNotFoundError(done)
        rec=_dev_year(src,out,year,cost);records[str(year)]=sha(out/str(year)/"complete.json")
    json_save(out/"complete.json",dict(status="DEVELOPMENT_EXECUTION_COMPLETE",years=years,annual=records,protocol=sha(protocol)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("dev","project","score"));parser.add_argument("source",type=Path);parser.add_argument("out",type=Path)
    parser.add_argument("--years",type=int,nargs="+",default=list(range(2012,2026)));parser.add_argument("--wait",action="store_true")
    parser.add_argument("--selection",type=Path);parser.add_argument("--choice-seal",type=Path);parser.add_argument("--cost",type=float,default=DEFAULT_COST)
    args=parser.parse_args()
    if args.mode=="dev":development(args.source,args.out,args.years,args.cost,args.wait)
    elif args.mode=="project":project_folder(args.source,args.out,args.cost,args.selection)
    else:
        if not args.choice_seal:parser.error("score requires --choice-seal")
        score_folder(args.source,args.out,args.choice_seal,args.cost,args.selection)
