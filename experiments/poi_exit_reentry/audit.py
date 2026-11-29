"""Independent raw BBO reconciliation and entry-anchored path of realized exits.

The original entry remains the origin for the move classification. Post-exit extension
measured from the old fill is a separate column. No class is used as a decision input.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


OUT = Path("research_results/poi_exit_reentry")
SRC = Path("data/derived/full_mbo_v1")
NS = 10**9
HORIZONS = (5,15,30,60)
EPS = 1e-8


def read_book(key, begin, end):
    cols = ["available_ns","bid_nano","ask_nano","valid","epoch","bid_size","ask_size"]
    table = pq.read_table(SRC/"market"/key/"quotes.parquet",columns=cols,
                          filters=[("available_ns",">=",begin),("available_ns","<=",end)],
                          use_threads=False)
    t,b,a,ok,epoch,bsize,asize = [table[k].to_numpy() for k in cols]
    assert len(t) and (np.diff(t)>=0).all()
    ok = ok & (a>b) & (b>0)
    first = np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
    last = np.r_[first[1:]-1,len(t)-1]
    valid = np.logical_and.reduceat(ok,first) & (np.minimum.reduceat(epoch,first)==np.maximum.reduceat(epoch,first))
    t,b,a,epoch,bsize,asize = [v[last] for v in (t,b,a,epoch,bsize,asize)]
    cut = (np.diff(t)>15*NS) | (np.diff(epoch)!=0) | (~valid[:-1]) | (~valid[1:])
    return t,b/NS,a/NS,bsize,asize,valid,np.r_[np.flatnonzero(cut)+1,len(t)]


def sustained(t, path, peak, floor, hold_s):
    high = np.flatnonzero(path>=peak-EPS)
    if not len(high):
        return False
    i = high[0]
    # Piecewise constant quote is observable up to next publication. Last stamp
    # is the endpoint of the interval, so cannot grant any time beyond it.
    mask = (path[i:] >= floor-EPS)
    starts = np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
    if not len(starts):
        return False
    ends = np.minimum(np.flatnonzero(mask & ~np.r_[mask[1:],False])+1,len(mask)-1)
    return bool(np.any(t[i+ends]-t[i+starts]>=hold_s*NS))


def analyze_origin(row,book):
    t,b,a,bs,az,valid,breaks = book
    old = t.searchsorted(row.exit_ns)
    entry = t.searchsorted(row.entry_ns)
    assert t[old]==row.exit_ns and t[entry]==row.entry_ns
    end_of_segment = breaks[breaks.searchsorted(entry,side="right")]
    assert valid[entry] and valid[old] and entry<=old<end_of_segment
    old_mark,old_enter = (b,a) if row.side==1 else (a,b)
    np.testing.assert_allclose([old_enter[entry],old_mark[old]], [row.entry_px,row.exit_px],atol=1e-8,rtol=0)
    np.testing.assert_allclose(row.parent_cash,row.side*(row.exit_px-row.entry_px),atol=1e-8,rtol=0)
    fresh = t.searchsorted(row.exit_ns+100_000_000)
    session_end = pd.Timestamp(f"{row.date} 17:00",tz="America/New_York").value
    fresh_known = fresh<end_of_segment and t[fresh]<=row.exit_ns+NS and t[fresh]<session_end
    pre = row.side*(old_mark[entry:old+1]-row.entry_px)
    risk = row.planned_risk
    base = dict(origin_id=row.origin_id,date=row.date,side=row.side,parent_cash=row.parent_cash,
                parent_risk=risk,reason=row.exit_kind,pre_mfe=max(0.,pre.max()),pre_mae=max(0.,-pre.min()),
                old_close_size=(bs if row.side==1 else az)[old],
                fresh_ns=t[fresh] if fresh_known else -1)
    data = []
    for h in HORIZONS:
        requested = row.exit_ns+h*60*NS
        deadline = min(requested,session_end)
        last = min(end_of_segment-1,t.searchsorted(deadline,side="right")-1)
        covers = t[end_of_segment-1]>=deadline
        full = covers and requested<=session_end
        timer = t.searchsorted(deadline)
        cash_known = full and timer<end_of_segment and t[timer]-deadline<=NS and t[timer]<=session_end
        record = dict(base,h=h,full=full,covered_s=(min(t[end_of_segment-1],deadline)-row.exit_ns)/NS,
                      cash_known=cash_known,requested_end_ns=requested)
        times = t[entry:last+1]
        path = row.side*(old_mark[entry:last+1]-row.entry_px)
        if covers and times[-1]<deadline:
            times = np.r_[times,deadline]
            path = np.r_[path,path[-1]]
        rel = path/risk
        stop = np.flatnonzero(rel<=-1+EPS)
        before_stop = rel[:stop[0]] if len(stop) else rel
        before_end = times[:len(before_stop)]
        record.update(total_mfe=max(0.,path.max()),total_mae=max(0.,-path.min()),
                      clean_mfe_R=max(0.,before_stop.max()) if len(before_stop) else 0.,
                      pre_mfe_R=base["pre_mfe"]/risk,total_mfe_R=max(0.,rel.max()),
                      sustained4=sustained(times,rel,4.,2.,60),
                      clean_sustained4=sustained(before_end,before_stop,4.,2.,60))
        if cash_known:
            m = old_mark[timer]
            record["held_cash_raw"] = row.side*(m-row.exit_px)
            if fresh_known:
                record["add2_cash_raw"] = record["held_cash_raw"]+row.side*(m-old_enter[fresh])
                record["reverse_cash_raw"] = -row.side*(old_enter[timer]-old_mark[fresh])
        if fresh_known and t[fresh]<deadline:
            for name,direction,entry_prices,marks in (("same",row.side,old_enter,old_mark),
                                                       ("opposite",-row.side,old_mark,old_enter)):
                if cash_known:
                    net = direction*(marks[fresh:timer+1]-entry_prices[fresh])
                    record[name+"_mfe_raw"] = max(0.,net.max())
                    record[name+"_mae_raw"] = max(0.,-net.min())
                    peak = np.maximum.accumulate(np.maximum(0.,net))
                    record[name+"_dd_raw"] = (peak-net).max()
                before = min(t.searchsorted(deadline),end_of_segment)
                net = direction*(marks[fresh:before]-entry_prices[fresh])
                for basis,unit in (("",row.g_risk),("parent_",row.planned_risk)):
                    red = np.flatnonzero(net<=-unit+EPS)
                    for multiple in (1,2,4):
                        green = np.flatnonzero(net>=multiple*unit-EPS)
                        label = np.nan
                        if len(red) or len(green) or full:
                            label = float(len(green)>0 and (not len(red) or green[0]<red[0]))
                        record[f"{name}_{basis}clean_{multiple}r"] = label
        data.append(record)
    return data


def distribution(sample):
    rows = []
    for (h,win),group in sample.groupby(["h",sample.parent_cash.gt(0)]):
        known = group[group.full]
        for label,q in (("at_exit",group),("entry_to_horizon",known)):
            v = q.pre_mfe_R if label=="at_exit" else q.total_mfe_R
            counts = np.histogram(v,[-np.inf,1-EPS,2-EPS,4-EPS,np.inf])[0]
            rows.append(dict(h=h,parent_positive=win,origin=label,denom=len(q),below_1R=counts[0],
                             from_1_to_2R=counts[1],from_2_to_4R=counts[2],at_least_4R=counts[3]))
        keep = known.pre_mfe_R>=4-EPS
        rows.append(dict(h=h,parent_positive=win,origin="timing_4R_complete",denom=len(known),
                         already_by_exit=keep.sum(),first_after_exit=((~keep)&(known.total_mfe_R>=4-EPS)).sum(),
                         clean_4R=(known.clean_mfe_R>=4-EPS).sum(),persisted_4R=known.sustained4.sum(),
                         clean_persisted_4R=known.clean_sustained4.sum()))
    return pd.DataFrame(rows)


def main():
    f = pd.read_parquet(OUT/"origins.parquet")
    primary = f[f.joint_favorable]
    cat = {c["date"]:c for c in json.loads((SRC/"training_catalog.json").read_text())["captures"] if c["eligible"]}
    data = []
    for day,rows in primary.groupby("date"):
        book = read_book(cat[day]["key"],int(rows.entry_ns.min())-NS,
                         int(rows.exit_ns.max())+3602*NS)
        for row in rows.itertuples():
            data.extend(analyze_origin(row,book))
    sample = pd.DataFrame(data)
    assert len(sample)==4*len(primary) and not sample.duplicated(["origin_id","h"]).any()
    distribution(sample).to_csv(OUT/"entry_anchored_distribution.csv",index=False)
    sample.to_parquet(OUT/"independent_audit_paths.parquet",index=False)
    print(f"{len(primary)} reconciled exits, {len(sample)} horizon checks")


def compare():
    a = pd.read_parquet(OUT/"independent_audit_paths.parquet")
    names = [f"{base}clean_{n}r" for base in ("","parent_") for n in (1,2,4)]
    cols = ["origin_id","horizon_min","direction","terminal_cash","entry_ns","held_terminal",
            "terminal_cash","mfe","mae","dd",*names]
    p = pd.read_parquet(OUT/"replay.parquet",columns=list(dict.fromkeys(cols)))
    totals = {}
    for name in ("same","opposite"):
        s = a.merge(p[p.direction==name],how="left",left_on=["origin_id","h"],
                    right_on=["origin_id","horizon_min"],validate="one_to_one")
        assert len(s)==len(a) and s.direction.notna().all()
        tests = {"fresh_ns":"entry_ns","held_cash_raw":"held_terminal",
                 name+"_mfe_raw":"mfe",name+"_mae_raw":"mae",name+"_dd_raw":"dd"}
        tests.update({name+"_"+var:var for var in names})
        if name=="opposite":
            tests["reverse_cash_raw"]="terminal_cash"
        else:
            s["new_cash_raw"] = s.add2_cash_raw-s.held_cash_raw
            tests["new_cash_raw"]="terminal_cash"
        for raw,field in tests.items():
            np.testing.assert_allclose(s[raw],s[field],equal_nan=True,atol=1e-7,rtol=0,
                                       err_msg=f"{name}, {raw} vs {field}")
        totals[name] = len(s)
    (OUT/"independent_audit.json").write_text(json.dumps(
        dict(parent_exits=int(a.origin_id.nunique()),action_horizons=totals,
             fields=["entry_ns","held_terminal","terminal_cash","mfe","mae","dd",*names],
             source="independent native BBO reconstruction; all selected resolved historical exits"),indent=2))
    print(totals)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare()
    else:
        main()
