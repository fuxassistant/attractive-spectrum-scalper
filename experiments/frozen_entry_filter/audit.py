"""Independent forward-only check of Renko signals, executable paths, and the frozen ledger."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "research_results"
OUT = RESULT / "frozen_entry_filter"
DEST = OUT / "audit"
MARKET = RESULT / "poi_stall_transfer/map"
PREV = RESULT / "entry_retest_study/forward/native"
NS = 10**9
DELAY = NS//10


def portable(utc):
    for folder in [OUT/"native"/utc, PREV/utc]:
        if (folder/"quotes.parquet").is_file():
            return folder
    return None


def bounds(date):
    local = pd.Timestamp(date)
    start = (local-pd.Timedelta(days=1)+pd.Timedelta(hours=18)).tz_localize("America/New_York")
    stop = (local+pd.Timedelta(hours=17)).tz_localize("America/New_York")
    return start.value,stop.value


def read_quotes(folder, start, stop, cols):
    table = pq.read_table(folder/"quotes.parquet", columns=cols,
                          filters=[("available_ns",">=",int(start)),("available_ns","<",int(stop))],
                          use_threads=False)
    return [table[k].to_numpy() for k in cols]


def anchor(date):
    """The organizer used the first published change or segment edge within the session."""
    lo,hi = bounds(date)
    for stamp in pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()):
        utc = str(stamp.date())
        src = portable(utc)
        if src is not None:
            times,bid,ask = read_quotes(src,lo,hi,["available_ns","bid_nano","ask_nano"])
            if len(times):
                return int((ask[0]+bid[0])//2),int(times[0])
    raise AssertionError(f"Missing first organizer publication for {date}")


@njit(cache=True)
def stream_prefix(times, mid, grid_anchor, step, wanted):
    """Emit decisions only at the requested quote indices; no reverse lookup across a later pivot."""
    n = len(wanted)
    result = np.full((n,6),-1,np.int64)
    ix = 0
    close = 0
    aligned = False
    direction = 0
    count = 0
    start = -1
    last_body = -1
    older_start = -1
    older_end = -1
    for i in range(wanted[-1]+1):
        is_print = False
        before = count
        now = times[i]
        if not aligned:
            if (mid[i]-grid_anchor)%step == 0:
                aligned = True
                start = now
                close = mid[i]
        else:
            change = mid[i]-close
            sign = 1 if change>0 else -1
            whole = abs(change)//step
            flip = direction != 0 and sign != direction
            if whole >= (2 if flip else 1):
                is_print = True
                if flip:
                    older_start,older_end = start,last_body
                    start = last_body
                    before = 0
                count = before+whole-int(flip)
                direction = sign
                last_body = now
                close += sign*whole*step
        while ix < n and wanted[ix] == i:
            result[ix,0] = direction
            result[ix,1] = before
            result[ix,2] = count
            result[ix,3] = older_start
            result[ix,4] = older_end
            result[ix,5] = int(is_print)
            ix += 1
    return result


def execute(times,bid,ask,o):
    entry = o.signal_ns+DELAY
    assert o.entry_ns==entry
    if entry>times[-1]:
        assert not o.entry_known and not np.isfinite(o.hold_cash) and o.hold_exit_ns<0
        return "missing_entry"
    assert o.entry_known
    at = times.searchsorted(entry,side="right")-1
    assert o.entry_bid==bid[at]/NS and o.entry_ask==ask[at]/NS
    paid = ask[at] if o.side==1 else bid[at]
    liq = bid if o.side==1 else ask
    timer = entry+900*NS
    edge = times.searchsorted(timer,side="right")
    mark = o.side*(liq[at:edge]-paid)
    hit = np.flatnonzero((mark>=8*NS)|(mark<=-4*NS))
    if len(hit):
        k = hit[0]
        trigger = entry if k==0 else times[at+k]
        reason = 1 if mark[k]>=8*NS else -1
    elif timer<=times[-1]:
        trigger,reason = timer,0
    else:
        trigger,reason = -1,-1
    assert (o.hold_trigger_ns,o.hold_reason)==(trigger,reason), (o.date,o.origin_id,trigger,o.hold_trigger_ns)
    fill = trigger+DELAY if 0<=trigger<=times[-1]-DELAY else -1
    assert fill==o.hold_exit_ns
    if fill<0:
        assert not np.isfinite(o.hold_cash)
        return "missing_exit"
    reference = o.side*(liq[times.searchsorted(fill,side="right")-1]-paid)/NS
    assert abs(reference-o.hold_cash)<1e-9
    return {-1:"sl",0:"timer",1:"tp"}[reason]


def verify_admission(rows, utc, label):
    src = portable(utc)
    ad = pd.read_parquet(src/"admission.parquet")
    selector = json.loads((src/"receipt.json").read_text())["selection_available_ns"]
    ids = ad.available_ns.to_numpy().searchsorted(rows.signal_ns.to_numpy(),"right")-1
    assert ids.min()>=0
    seen = ad.iloc[ids]
    grid,at = seen.t_ns.to_numpy(),seen.available_ns.to_numpy()
    if "admission_ns" in rows:
        np.testing.assert_array_equal(rows.admission_ns, at)
    assert (grid>=selector).all() and (grid<at).all() and (at-grid<=NS).all()
    assert (at<=rows.signal_ns.to_numpy()).all() and (rows.signal_ns.to_numpy()-at<=2*NS).all()
    assert (pd.to_datetime(grid,unit="ns",utc=True).tz_convert("Europe/London").hour>=8).all()
    assert (pd.to_datetime(grid,unit="ns",utc=True).tz_convert("America/New_York").hour<17).all()
    if label=="old" or not (PREV/utc).is_dir():
        assert seen.entry_allowed.all()


def old_offers():
    old = pd.read_parquet(RESULT/"poi_contact_decision/forward.parquet")
    sp = pd.read_parquet(RESULT/"renko_passage_atlas/forward/parent.parquet",columns=["origin_id","x_spread"])
    return old.merge(sp,on="origin_id",validate="one_to_one")


def queue(frame, allow):
    chosen = []
    available = -1
    for row,allowed in zip(frame.itertuples(),allow):
        if allowed and row.signal_ns>=available:
            chosen.append(row.origin_id)
            available = row.hold_exit_ns if row.hold_exit_ns>=0 else row.entry_ns+900*NS+DELAY
    return chosen


def audit(frame,label):
    d = frame.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    raw = np.rint(d.x_spread.astype("float64")*10).astype("int64")*100_000_000
    base = d.scale.eq(5) & d.prior_seconds.gt(900)
    strict = base & raw.gt(300_000_000) & raw.le(NS)
    allowed = base & (np.searchsorted([.3,1.],d.x_spread.to_numpy(dtype="float32"))==1)
    selected = queue(d,allowed)
    if label=="old":
        req = pd.read_parquet(RESULT/"poi_contact_decision/entry_plan/forward_requests.parquet")
        ledger = pd.read_parquet(RESULT/"poi_contact_decision/entry_plan/forward_trades.parquet")
        assert set(d.loc[allowed,"origin_id"])==set(req.loc[req.plan.eq(1),"origin_id"])
        assert selected==ledger.origin_id.tolist() and len(selected)==25 and allowed.sum()==31
    else:
        assert d.empty or d.date.min()>"2026-09-10"
    origins = []
    prefix_cuts = 0
    for date,dayrows in d.groupby("date"):
        lo,hi = bounds(date)
        zero,anchor_ns = anchor(date)
        for utc,rows in dayrows.groupby("utc_date"):
            verify_admission(rows,utc,label)
            tm,bid,ask,valid,epoch = read_quotes(MARKET/utc,lo,hi,["available_ns","bid_nano","ask_nano","valid","epoch"])
            valid = valid & (bid>0) & (ask>bid)
            cuts = np.flatnonzero(np.r_[True,(np.diff(tm)>5*NS)|(valid[1:]!=valid[:-1])|(epoch[1:]!=epoch[:-1]),True])
            for start,g in rows.groupby("segment_start"):
                begin = tm.searchsorted(start)
                assert tm[begin]==start and valid[begin]
                end = cuts[cuts.searchsorted(begin,"right")]
                t,b,a = tm[begin:end],bid[begin:end],ask[begin:end]
                assert (g.support_end_ns==t[-1]).all(),(date,start,g.support_end_ns.iat[0],t[-1])
                m=(b+a)//2
                for scale,h in g.groupby("scale"):
                    h = h.sort_values(["signal_ns","family"])
                    idx = t.searchsorted(h.signal_ns.to_numpy())
                    np.testing.assert_array_equal(t[idx],h.signal_ns)
                    vals = stream_prefix(t,m,zero,int(scale*NS),idx)
                    assert (anchor_ns<=h.signal_ns).all()
                    assert (vals[:,5]==1).all() and (vals[:,0]==h.side).all()
                    confirm=h.family.str.replace("trend","",regex=False).astype(int).to_numpy()
                    assert ((vals[:,1]<confirm)&(confirm<=vals[:,2])).all()
                    assert ((vals[:,3]<=vals[:,4])&(vals[:,4]<h.signal_ns.to_numpy())&(vals[:,3]>=0)).all()
                    if "prior_start_ns" in h:
                        np.testing.assert_array_equal(h.prior_start_ns,vals[:,3])
                        np.testing.assert_array_equal(h.prior_pivot_ns,vals[:,4])
                    np.testing.assert_allclose((vals[:,4]-vals[:,3])/NS,h.prior_seconds,rtol=0,atol=1e-8)
                    spread_nano = a[idx]-b[idx]
                    np.testing.assert_array_equal(spread_nano,raw.loc[h.index].to_numpy())
                    # Physical truncation at the middle signal must give exactly the same observable variables.
                    pos = len(idx)//2
                    edge = idx[pos]+1
                    np.testing.assert_array_equal(stream_prefix(t[:edge],m[:edge],zero,int(scale*NS),
                                                               idx[pos:pos+1])[0], vals[pos])
                    prefix_cuts+=1
                    for row in h.itertuples():
                        reason=execute(t,b,a,row)
                        origins.append(dict(origin_id=row.origin_id,date=date,reason=reason))
    assert len(origins)==len(frame)
    accepted=d[d.origin_id.isin(selected)]
    observed=accepted.hold_cash.dropna()
    strict_ledger=d[d.origin_id.isin(queue(d,strict))]
    stats=dict(proposals=len(frame),audited_sample_present=bool(len(frame)),
               signals_replayed=len(origins),raw_executions_replayed=len(origins),
               prefix_cuts=prefix_cuts,requests=int(allowed.sum()),admitted=len(selected),
               known=len(observed),unknown=int(len(accepted)-len(observed)),known_cash=round(observed.sum(),8) if len(frame) else None,
               strict_requests=int(strict.sum()),strict_admitted=len(strict_ledger),
               strict_known=int(strict_ledger.hold_cash.notna().sum()),
               strict_cash=round(strict_ledger.hold_cash.sum(),8) if len(frame) else None,
               reasons=pd.Series([r["reason"] for r in origins]).value_counts().to_dict())
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/(label+".json")).write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(label,stats,flush=True)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("variants",nargs="*",default=["old","gc_only","exact"])
    for name in cmd.parse_args().variants:
        audit(old_offers() if name=="old" else pd.read_parquet(OUT/(name+".parquet")),name)
