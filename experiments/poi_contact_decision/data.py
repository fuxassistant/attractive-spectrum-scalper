"""One causal liquidation choice at the first contact with a frozen forward POI."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.renko_passage_atlas import paths

NS = 10**9
LATENCY = NS//10
ATLAS = paths.OUT
OUT = ATLAS.parent/"poi_contact_decision"
BANK = ATLAS.parent/"gc_weekly_sequence_20261124"
FEATURE_GROUPS = {
    "position": ["elapsed_s","mark","spread"],
    "path": ["mfe","mae","giveback","mark_change_1s","mark_change_5s","path_efficiency",
             "quote_changes","approach_velocity","turns_2","turns_5"],
    "context": ["level_distance","level_scales","level_events","level_age_s","level_direction",
                "prior_bricks","prior_seconds","prior_net"],
}
STATUSES = ["contact","no_level","already_crossed_at_entry","mandatory_first","censored_before_contact","missing_entry"]
KEYS = ["origin_id","date","utc_date","symbol","segment_start","fold_id","session_bucket","family",
        "scale","side","signal_ns","entry_ns","priority"]
PRIORITY = {(5.,"trend3"):0,(5.,"trend2"):1,(2.,"trend3"):2,(2.,"trend2"):3}


@njit(cache=True,nogil=True)
def scan(t,bid,ask,entry,side,level_nano):
    """Timeline in one continuous BBO epoch. A -1 level means the side has no POI."""
    i = np.searchsorted(t,entry,"right")-1
    if i<0 or entry>t[-1]:
        return 5,-1,-1,-1,-1,np.nan,-1,np.nan
    deadline = entry+900*NS
    paid = ask[i] if side==1 else bid[i]
    mark_book = bid if side==1 else ask
    j = -1
    trigger,reason = -1,-1
    status = 4
    if level_nano<0:
        status = 1
    elif side*(bid[i]+ask[i]-2*level_nano)>=0:
        status = 2
    for k in range(i,len(t)):
        now = entry if k==i else t[k]
        if now>deadline:
            break
        mark = side*(mark_book[k]-paid)
        if mark>=8*NS or mark<=-4*NS:
            trigger = now
            reason = 1 if mark>=8*NS else -1
            break
        if status==4 and k>i and now<deadline and side*(bid[k]+ask[k]-2*level_nano)>=0:
            status,j = 0,k
    if trigger<0 and deadline<=t[-1]:
        trigger,reason = deadline,0
    if trigger>=0 and status==4:
        status = 3
    hold_fill,close_fill = -1,-1
    hold_cash,close_cash = np.nan,np.nan
    if trigger>=0 and trigger+LATENCY<=t[-1]:
        hold_fill = trigger+LATENCY
        ix = np.searchsorted(t,hold_fill,"right")-1
        hold_cash = side*(mark_book[ix]-paid)/NS
    if j>=0 and t[j]+LATENCY<=t[-1]:
        close_fill = t[j]+LATENCY
        ix = np.searchsorted(t,close_fill,"right")-1
        close_cash = side*(mark_book[ix]-paid)/NS
    return status,j,trigger,reason,hold_fill,hold_cash,close_fill,close_cash


@njit(cache=True,nogil=True)
def state_features(t,bid,ask,entry,side,j):
    """All arguments are allowed to end at j. Quote counts ignore unchanged BBO."""
    i = np.searchsorted(t,entry,"right")-1
    paid = ask[i] if side==1 else bid[i]
    book = bid if side==1 else ask
    mark = side*(book[j]-paid)/NS
    peak, trough = 0.,0.
    travel,changes = 0,0
    for k in range(i,j+1):
        at = side*(book[k]-paid)/NS
        peak = max(peak,at)
        trough = min(trough,at)
        if k>i:
            travel += abs(bid[k]+ask[k]-bid[k-1]-ask[k-1])
            changes += int(bid[k]!=bid[k-1] or ask[k]!=ask[k-1])
    elapsed = (t[j]-entry)/NS
    delta = side*(bid[j]+ask[j]-bid[i]-ask[i])
    ix1 = np.searchsorted(t,max(entry,t[j]-NS),"right")-1
    ix5 = np.searchsorted(t,max(entry,t[j]-5*NS),"right")-1
    return np.array([elapsed,mark,(ask[j]-bid[j])/NS,peak,-trough,peak-mark,
                     side*(book[j]-book[ix1])/NS,side*(book[j]-book[ix5])/NS,
                     delta/travel if travel else 0.,float(changes),delta/(2*NS*elapsed)])


def source_data(forward=False):
    folder = ATLAS/"forward" if forward else ATLAS
    base = folder/"parent.parquet" if forward else BANK/"data/meta.parquet"
    columns = [c for c in KEYS if c not in ["priority","fold_id"]]
    d = pd.read_parquet(base,columns=columns+([] if forward else ["fold_id"]))
    if forward:
        d["fold_id"] = 44
    d["priority"] = [PRIORITY[(s,f)] for s,f in zip(d.scale,d.family)]
    if not forward:
        known = pd.read_parquet(BANK/"evaluation/ledger.parquet",columns=["origin_id","priority"])
        check = d.merge(known,on="origin_id",validate="one_to_one")
        assert len(check)==44200 and (check.priority_x==check.priority_y).all()
    maps = pd.read_parquet(folder/"map_features.parquet").set_index("origin_id").loc[d.origin_id]
    labels = pd.read_parquet(folder/"paths.parquet").set_index("origin_id").loc[d.origin_id]
    np.testing.assert_array_equal(d.entry_ns,labels.entry_ns)
    np.testing.assert_array_equal(d.signal_ns,maps.signal_ns)
    np.testing.assert_array_equal(d.symbol,maps.symbol)
    for key in ["support_end_ns","entry_bid","entry_ask","entry_known"]:
        d[key] = labels[key].to_numpy()
    for key in ["cash","reason","exit_ns","trigger_ns"]:
        d["hold_"+key] = np.where(d.side.eq(1),labels["long_"+key],labels["short_"+key])
    for key in ["level","distance","age_s","events","scales","direction"]:
        d["level" if key=="level" else "level_"+key] = np.where(
            d.side.eq(1), maps["poi_up_"+key],maps["poi_down_"+key])
    for key in ["prior_bricks","prior_net","prior_seconds"]:
        d[key] = maps[key].to_numpy()
    d["level_direction"] *= d.side
    confirmed = pd.read_parquet(folder/"map_events.parquet",columns=["date","symbol","segment_start","scale","available_ns"])
    return d,confirmed


def catalog_for(forward=False):
    catalog = paths.archive.replay.source_catalog()
    if forward:
        source = ATLAS.parent/"poi_stall_transfer/map"
        utc_dates = pd.read_parquet(ATLAS/"forward/parent.parquet",columns=["utc_date"]).utc_date.unique()
        for day in utc_dates:
            if (source/day/"quotes.parquet").exists():
                catalog[day] = ({"market":str(source/day)},None)
    return catalog


def per_day(pair,catalog,event_index):
    day,rows = pair
    samples = []
    prefix_count = 0
    for batch,raw,old_bid,old_ask in paths.quote_segments(day,rows,catalog):
        keep = np.r_[True,(np.diff(old_bid)!=0)|(np.diff(old_ask)!=0)]
        keep[-1] = True
        t,b,a = raw[keep],old_bid[keep],old_ask[keep]
        local_prefix = 0
        for o in batch.itertuples():
            side,entry = int(o.side),int(o.entry_ns)
            lvl = int(round(o.level*NS)) if np.isfinite(o.level) else -1
            s,j,tr,why,hx,hcash,cx,ccash = scan(t,b,a,entry,side,lvl)
            assert (tr,why,hx)==(o.hold_trigger_ns,o.hold_reason,o.hold_exit_ns)
            assert (np.isnan(hcash) and np.isnan(o.hold_cash)) or abs(hcash-o.hold_cash)<1e-9
            ei = t.searchsorted(entry,side="right")-1
            assert o.support_end_ns==t[-1] and bool(o.entry_known)==(s!=5)
            if o.entry_known:
                assert b[ei]==round(o.entry_bid*NS) and a[ei]==round(o.entry_ask*NS)
            decision = -1 if j<0 else int(t[j])
            feat = [np.nan]*13
            if j>=0:
                assert entry<decision<entry+900*NS and (tr<0 or decision<tr)
                vals = state_features(t,b,a,entry,side,j)
                counts = []
                for scale in (2,5):
                    clock = event_index.get((day,o.symbol,o.segment_start,scale))
                    counts.append(0 if clock is None else clock.searchsorted(decision,"right")-
                                  clock.searchsorted(entry,"right"))
                feat = [*vals,*counts]
                if local_prefix==0 or o.origin_id%229==0:
                    end = raw.searchsorted(decision,"right")
                    prefix,bb,aa = raw[:end],old_bid[:end],old_ask[:end]
                    trunc = scan(prefix,bb,aa,entry,side,lvl)
                    assert trunc[0]==0 and prefix[trunc[1]]==decision and trunc[6]==-1
                    observed = state_features(prefix,bb,aa,entry,side,trunc[1])
                    np.testing.assert_allclose(observed,vals,rtol=0,atol=1e-12)
                    local_prefix+=1
                    prefix_count+=1
            samples.append([o.origin_id,s,decision,cx,ccash,*feat])
    return samples,prefix_count


def build(forward):
    d,events = source_data(forward)
    catalog = catalog_for(forward)
    event_index = {key: np.sort(rows.available_ns.to_numpy()) for key,rows in
                   events[events.scale.isin([2,5])].groupby(["date","symbol","segment_start","scale"])}
    blocks = []
    checked = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(rows,n) in enumerate(pool.map(lambda pair:per_day(pair,catalog,event_index),d.groupby("date"))):
            blocks.extend(rows)
            checked+=n
            if i%60==0:
                print("forward" if forward else "archive","sessions",i+1,"origins",len(blocks),flush=True)
    fields = ["origin_id","status","decision_ns","close_exit_ns","close_cash",
              *FEATURE_GROUPS["position"],*FEATURE_GROUPS["path"]]
    d = d.merge(pd.DataFrame(blocks,columns=fields),on="origin_id",validate="one_to_one")
    assert len(d)==(787 if forward else 48203)
    d["eligible"] = d.status.eq(0)
    d["status"] = d.status.map(dict(enumerate(STATUSES)))
    d["level_age_s"] += ((d.decision_ns-d.signal_ns)/NS).where(d.eligible)
    assert d.eligible.equals(d.decision_ns.ge(0))
    assert d.close_cash.notna().equals(d.close_exit_ns.ge(0))
    both = d.eligible & d.hold_cash.notna()
    assert d.loc[both,"close_cash"].notna().all()
    assert (d.loc[both,"close_exit_ns"]<d.loc[both,"hold_exit_ns"]).all()
    dest=OUT/("forward.parquet" if forward else "origins.parquet")
    temp=dest.with_suffix(".partial")
    d.sort_values(["signal_ns","priority","origin_id"]).to_parquet(temp,index=False)
    temp.replace(dest)
    return dict(rows=len(d),dates=d.date.nunique(),eligible=int(d.eligible.sum()),paired_known=int(both.sum()),
                equal_mandatory_to_native=len(d),raw_prefix_checks=checked,
                states=d.status.value_counts().to_dict(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"features.json").write_text(json.dumps(FEATURE_GROUPS,indent=2))
    stats = {"forward": build(True),"archive": build(False),"latency_ns": LATENCY,
             "commission":0,"tp":8,"sl":4,"timer_s":900}
    (OUT/"data_receipt.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    main()
