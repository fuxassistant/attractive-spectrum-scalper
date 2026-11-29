"""Exogenous one-position clock and independent pure-Python native-replay validation."""
import argparse
from pathlib import Path
import json

from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS
from .verify import Order,Stop,replay,_native,_sources,ROOT,EXIT_REASONS
from spectrum.market.calendar import MarketCalendar
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


NS=10**9


def day_grid(date):
    begin=pd.Timestamp(date+" 08:15",tz="UTC").value
    return begin+np.arange(61,dtype=np.int64)*720*NS


def sequential_inputs(source,dates):
    """All exogenous slots. Nearest-edge return was fixed before observing fill and gate."""
    frames=[]
    for date in dates:
        path=source/"days"/(date+".parquet")
        names=pq.ParquetFile(path).schema_arrow.names
        wanted=KEY+["relative_position","spread","width","gate_ns","fill_offset","risk","entry_price",
            "setup_px","stop_px","target_px","status"]
        wanted += [k+"_"+arm for arm in ORDERS for k in ["net","mae","dd","hold","reason"]]
        day=pd.read_parquet(path,columns=[c for c in wanted if c in names])
        day["gate_ns"]=day.gate_ns.astype("Int64")
        clock=day_grid(date)
        for frac in [.50,.85]:
            use=day[day.scale_s.eq(360)&day.target_frac.eq(frac)&day.origin_ns.isin(clock)]
            # A short's normalized relative_position is 1-original_position; a tie strictly goes to LONG.
            # Derive each selected side from LONG orientation to avoid a rounding-induced double choice.
            long=use.loc[use.side.eq(1),["origin_ns","relative_position"]].set_index("origin_ns").relative_position
            side_by_clock=np.where(use.origin_ns.map(long).le(.5),1,-1)
            actual=use[use.side.eq(side_by_clock)]
            if actual.duplicated("origin_ns").any():
                raise ValueError("Two simultaneous positions could be proposed")
            g=pd.DataFrame({"date":date,"origin_ns":clock,"target_frac":frac}).merge(
                actual,on=["date","origin_ns","target_frac"],how="left",validate="one_to_one")
            g["eligible"]=g.side.notna()
            g["gate_ns"]=g.gate_ns.fillna(-1).astype("int64")
            for c in wanted:
                if c not in g:
                    g[c]=np.nan
            frames.append(g)
    return pd.concat(frames,ignore_index=True)


def account(all_slots,decisions,roles):
    rows=[]
    match=KEY+["gate_ns"]
    for role in roles:
        d=decisions[match+["arm_"+role]]
        g=all_slots.merge(d,on=match,how="left",validate="many_to_one").copy()
        if g.loc[g.gate_ns.ge(0),"arm_"+role].isna().any():
            raise ValueError("Missing frozen choice at a live gate")
        g["arm"]=g["arm_"+role].fillna(0).astype(int)
        g["policy"]=[ORDERS[k] for k in g.arm]
        g["role"]=role
        gate=g.gate_ns.ge(0).to_numpy()
        for typ in ["net","mae","dd","hold"]:
            mat=g[[typ+"_"+a for a in ORDERS]].to_numpy()
            g[typ]=np.where(gate,mat[np.arange(len(g)),g.arm],mat[:,0])
        # Outside support before placing an eligible order, or proven no-entry, no position was acquired.
        idle=~g.eligible|g.status.isin([0,3])
        g.loc[idle,"net"]=0.
        g["unknown"]=~idle&g.net.isna()
        rows.append(g[KEY+["gate_ns","eligible","fill_offset","status","arm","policy","role","net","mae","dd","hold","unknown"]])
    return pd.concat(rows,ignore_index=True)


def independent_check(slots,ledger,roles,output,native_root=SOURCE):
    """Rebuild orders/fills/exits from independent native quote windows; compare whole selected daily schedules."""
    config=json.loads((native_root/"protocol.json").read_text())["config"]
    sources=_sources({"start_date":"2025-10-01","end_exclusive":"2026-05-01"})
    plans=[Stop(0.,0.,float(a),float(w),float(floor) if floor is not None else np.nan,float(age))
           for _,a,w,floor,age in config["treatments"]]
    calendar=MarketCalendar()
    rows=[]
    failures=[]
    for date,day in slots.groupby("date"):
        src=sources[date]
        source=ROOT/src["market"]/"quotes.parquet"
        day_ledger=ledger[ledger.date.eq(date)&ledger.role.isin(roles)].set_index(["origin_ns","target_frac","role"])
        for origin,group in day[day.eligible].groupby("origin_ns"):
            raw=_native(source,int(origin),calendar,360,667)
            if raw is None:
                raise AssertionError("No native support for a causal proposal")
            for s in group.itertuples(index=False):
                order=Order(int(s.side),s.setup_px,max(.1,round(np.rint(.12*s.width/.1)*.1,8)),s.target_px,s.stop_px,s.risk)
                # Identical exits chosen by multiple roles are independently recomputed once.
                by_arm={}
                for role in roles:
                    row=day_ledger.loc[(origin,s.target_frac,role)]
                    arm=int(row.arm)
                    if arm not in by_arm:
                        by_arm[arm]=replay(raw[:3],int(origin),order,plans[arm])
                    v=by_arm[arm]
                    value=v.get("net",0. if v["status"] in ("NO_ENTRY","MISSED") else np.nan)
                    equal=np.isclose(value,row.net,rtol=0,atol=1e-7,equal_nan=True)
                    if s.gate_ns>=0:
                        expected_status="COMPLETE" if np.isfinite(row.net) else "UNKNOWN"
                    else:
                        expected_status={0:"NO_ENTRY",1:"COMPLETE",2:"UNKNOWN",3:"MISSED"}[int(s.status)]
                    equal &= v["status"]==expected_status
                    if s.fill_offset>=0:
                        equal &= int(v.get("entry_offset_ns",-1))==int(s.fill_offset)
                        equal &= np.isclose(v.get("entry_price",np.nan),s.entry_price,atol=1e-7,rtol=0)
                    else:
                        equal &= "entry_offset_ns" not in v
                    if np.isfinite(value) and "hold_s" in v:
                        # The pointwise source saves hold_hard only for gated rows.
                        if s.gate_ns>=0:
                            equal &= np.isclose(v["hold_s"],row.hold,atol=1e-7,rtol=0)
                            equal &= abs(int(v["exit_offset_ns"])-(int(s.fill_offset)+int(round(row.hold*NS))))<=1
                            reason=getattr(s,"reason_"+ORDERS[arm])
                            equal &= np.isfinite(reason) and v["reason"]==EXIT_REASONS[int(reason)]
                        equal &= 0<=v["hold_s"]<=540+1e-8
                        equal &= np.isclose(v["mae"],row.mae,atol=1e-7,rtol=0)
                        equal &= np.isclose(v["giveback"],row.dd,atol=1e-7,rtol=0)
                    if not equal:
                        failures.append(dict(date=date,origin=int(origin),frac=s.target_frac,role=role,
                            expected=float(row.net),actual=float(value),status=v["status"]))
                    rows.append((date,int(origin),s.target_frac,role,arm,v["status"],v.get("reason"),value,
                                 v.get("entry_offset_ns",-1),v.get("exit_offset_ns",-1),
                                 v.get("entry_price",np.nan),v.get("exit_price",np.nan),v.get("hold_s",np.nan),bool(equal)))
        print("native",date,len(rows),"failures",len(failures),flush=True)
    result=pd.DataFrame(rows,columns=["date","origin_ns","target_frac","role","arm","status","reason","native_net",
                                      "native_entry_offset_ns","native_exit_offset_ns","native_entry_price","native_exit_price","native_hold_s","equal"])
    result.to_parquet(output/"native_portfolio.parquet",index=False)
    (output/"native_receipt.json").write_text(json.dumps(dict(rows=len(result),failed=len(failures),
        dates=sorted(result.date.unique()),examples=failures[:20],skipped_ineligible=int((~slots.eligible).sum())),indent=2))
    if failures:
        raise AssertionError(str(failures[:2]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--final",type=Path)
    parser.add_argument("--root",type=Path,default=DEST)
    args=parser.parse_args()
    if args.smoke:
        dates=["2025-10-01"]
        slots=sequential_inputs(SOURCE,dates)
        g=slots[slots.gate_ns.ge(0)][KEY+["gate_ns"]].copy()
        g["arm_hard"]=0
        g["arm_mixed"]=np.arange(len(g))%len(ORDERS)
        roles=["hard","mixed"]
        dest=args.root/"dev_replay_check"
    else:
        if not args.final:
            raise ValueError("Supply frozen final run")
        dest=args.final
        f=json.loads((dest/"freeze.json").read_text())
        dates=f["evaluation_dates"]
        roles=["hard","tight","selected","adaptive"]
        g=pd.read_parquet(dest/"gated_decisions.parquet")
        slots=sequential_inputs(SOURCE,dates)
    dest.mkdir(exist_ok=True,parents=True)
    ledger=account(slots,g,roles)
    ledger.to_parquet(dest/"portfolio.parquet",index=False)
    independent_check(slots,ledger,roles,dest)


if __name__=="__main__":
    main()
