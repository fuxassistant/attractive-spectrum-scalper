"""Independently reprice an already-issued, released-account policy on the raw quote clock."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from evaluate import ci
from ledger import HERE, RUN, RESEARCH, NS


DELAYS_MS = (50, 100, 200, 500)
GC_TICK = .10


def offers(freeze_timer=False):
    ledger = pd.read_parquet(HERE / "ledger.parquet")
    p = pd.read_parquet(RUN / "race/predictions.parquet", columns=["variant","origin_id","p_follow"])
    p = p[p.variant.eq("race_tree")].drop(columns="variant")
    assert len(p) == 44200
    d = ledger.merge(p, on="origin_id", validate="one_to_one")
    d["action"] = np.select([d.p_follow >= .55, d.p_follow <= .45], [1,-1], default=0)
    d = d[d.action.ne(0)].sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    assert len(d) == 2500
    d["signed_side"] = d.side * d.action
    d["archived_cash"] = np.where(d.action.eq(1), d.follow, d.opp)
    for ms in DELAYS_MS:
        lag = ms * 10**6
        entry = d.signal_ns + lag
        start_clock = d.entry_ns if freeze_timer else entry
        deadline = start_clock + 900*NS
        reverses = d.flip_ns.ge(0) & d.flip_ns.lt(deadline)
        # If a reversal was published while entry was still in flight, close after
        # the recorded entry. Retain the original mechanical reversal when inverted.
        trigger = np.where(reverses, np.maximum(entry, d.flip_ns), deadline)
        close = trigger + lag
        d[f"entry_{ms}"] = entry
        d[f"trigger_{ms}"] = trigger
        d[f"close_{ms}"] = np.where(close <= d.support_end_ns, close, -1)
        d[f"early_flip_{ms}"] = reverses & d.flip_ns.lt(entry)
    np.testing.assert_array_equal(d.entry_100, d.entry_ns)
    np.testing.assert_array_equal(d.close_100, d.exit_ns)
    return d


def make_filters(targets):
    """Fetch only the preceding 5s of each wanted clock; merge overlapping windows."""
    spans = []
    for end in np.unique(targets):
        begin = int(end - 5*NS)
        if spans and begin <= spans[-1][1]:
            spans[-1][1] = int(end)
        else:
            spans.append([begin, int(end)])
    return [[("available_ns",">=",begin),("available_ns","<=",end)] for begin,end in spans]


def read_day(task):
    source, g = task
    # Ledger preserves segment starts indirectly; obtain the published per-candidate
    # segment ID (including date and epoch) separately in main.
    clocks = {}
    for ms in DELAYS_MS:
        for label in ["entry","close"]:
            at = g[f"{label}_{ms}"].to_numpy()
            supported = (at >= g.segment_start.to_numpy()) & (at <= g.support_end_ns.to_numpy())
            clocks[(ms,label)] = (at, supported)
    requested = np.concatenate([at[support] for at,support in clocks.values()])
    columns = ["available_ns","bid_nano","ask_nano","epoch","valid"]
    result = {"origin_id": g.origin_id.to_numpy()}
    if len(requested):
        tape = pq.read_table(source, columns=columns, filters=make_filters(requested),use_threads=False).to_pandas()
        stamp = tape.available_ns.to_numpy()
        assert len(stamp) and np.all(stamp[1:] >= stamp[:-1])
    for (ms,label),(at,supported) in clocks.items():
        for field in ["bid","ask"]:
            result[f"{label}_{field}_{ms}"] = np.full(len(g),np.nan)
        if not supported.any():
            continue
        # Right search retains the final record if receive timestamps coincide.
        index = np.searchsorted(stamp, at[supported], side="right") - 1
        assert (index >= 0).all()
        q = tape.iloc[index]
        assert q.valid.all() and (q.ask_nano > q.bid_nano).all() and (q.bid_nano > 0).all()
        assert np.array_equal(q.epoch, g.loc[supported,"epoch"])
        assert (q.available_ns.to_numpy() >= g.loc[supported,"segment_start"].to_numpy()).all()
        ages = at[supported] - q.available_ns.to_numpy()
        assert (ages >= 0).all() and (ages <= 5*NS).all()
        for field in ["bid","ask"]:
            result[f"{label}_{field}_{ms}"][supported] = q[field+"_nano"].to_numpy()/NS
    return pd.DataFrame(result)


def admitted(d, ms):
    chosen = np.zeros(len(d),bool)
    free = -1
    for i,(at,end) in enumerate(zip(d.signal_ns,d[f"close_{ms}"])):
        if at >= free:
            chosen[i] = True
            free = end if end >= 0 else at + 901*NS
    return chosen


def native_fills(d):
    sys.path.insert(0,str(RESEARCH/"gc_renko100_20261123/data"))
    import build as raw
    catalog = raw.replay.source_catalog()
    jobs = []
    for date,g in d.groupby("utc_date", sort=True):
        source = catalog[date][0]
        assert set(g.symbol) == {source["entry"]["selection"]["symbol"]}
        jobs.append((Path(source["market"])/"quotes.parquet",g))
    frames = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,part in enumerate(pool.map(read_day,jobs),1):
            frames.append(part)
            if i%50 == 0:print("verified native quote days",i,"/",len(jobs),flush=True)
    cash = pd.concat(frames,ignore_index=True)
    d = d.merge(cash,on="origin_id",validate="one_to_one")
    absolute_side = d.signed_side.to_numpy()
    for ms in DELAYS_MS:
        d[f"px_in_{ms}"] = np.where(absolute_side==1,d[f"entry_ask_{ms}"],d[f"entry_bid_{ms}"])
        d[f"px_out_{ms}"] = np.where(absolute_side==1,d[f"close_bid_{ms}"],d[f"close_ask_{ms}"])
        d[f"cash_{ms}"] = absolute_side*(d[f"px_out_{ms}"]-d[f"px_in_{ms}"])
        d[f"used_{ms}"] = admitted(d,ms)
    np.testing.assert_allclose(d.cash_100,d.archived_cash,equal_nan=True,atol=1e-9)
    return d


def report(d, name="release_latency"):
    receipt_path = RUN/"anchor/released_fill_receipt.parquet"
    if receipt_path.exists():
        receipt = pd.read_parquet(receipt_path).set_index("origin_id",verify_integrity=True).sort_index()
        baseline = d.loc[d.used_100].set_index("origin_id",verify_integrity=True).sort_index()
        assert receipt.index.equals(baseline.index)
        for published, verified in [("entry_ns","entry_100"),("exit_ns","close_100"),
                                    ("action","action"),("absolute_side","signed_side")]:
            np.testing.assert_array_equal(receipt[published],baseline[verified])
        np.testing.assert_allclose(receipt.net,baseline.cash_100,equal_nan=True,atol=1e-9)
    shared_known = d[[f"cash_{t}" for t in DELAYS_MS]].notna().all(axis=1)
    shared_clock = d[[f"used_{t}" for t in DELAYS_MS]].all(axis=1)
    rows, weeks = [], []
    dates = np.sort(pd.read_parquet(HERE/"ledger.parquet",columns=["week"]).week.unique())
    for ms in DELAYS_MS:
        own = d[f"used_{ms}"].to_numpy()
        same = d.used_100.to_numpy()
        for account,mask in [("own_release",own),("fixed100",same),
                             ("fixed100_all_known",same & shared_known),
                             ("shared_admitted_and_known",shared_clock & shared_known)]:
            selected = d.loc[mask]
            live = selected[selected[f"cash_{ms}"].notna()]
            pay = live[f"cash_{ms}"]
            paired = live[live.cash_100.notna()]
            diffs = paired[f"cash_{ms}"] - paired.cash_100
            from_entry = -paired.signed_side*(paired[f"px_in_{ms}"]-paired.px_in_100)
            from_exit = paired.signed_side*(paired[f"px_out_{ms}"]-paired.px_out_100)
            np.testing.assert_allclose(diffs,from_entry+from_exit,atol=1e-10)
            week = live.groupby("week")[f"cash_{ms}"].agg(["size","sum"]).reindex(dates,fill_value=0)
            lo,hi = ci(week["sum"].to_numpy())
            wins = int((week["sum"]>1e-8).sum())
            rows.append(dict(account=account,latency_ms=ms,requests=len(d),submitted=len(selected),known=len(live),
                unknown=len(selected)-len(live),total=pay.sum(),mean=pay.mean(),traded_weeks=int((week["size"]>0).sum()),
                positive_weeks=wins,minus_best=pay.sum()-week["sum"].max(),ci_lo=lo,ci_hi=hi,
                paired_to_100=len(paired),paired_entry_change=from_entry.sum(),paired_exit_change=from_exit.sum(),
                gained_slots=int((own&~same).sum()),displaced_slots=int((same&~own).sum()),
                preentry_reversals=int(selected[f"early_flip_{ms}"].sum()),
                adverse_one_tick_whole_round=pay.sum()-GC_TICK*len(live),
                adverse_one_tick_each_fill=pay.sum()-2*GC_TICK*len(live)))
            for idx,w in week.iterrows():
                weeks.append(dict(week=idx,account=account,latency_ms=ms,known=int(w["size"]),net=w["sum"]))
    frame = pd.DataFrame(rows)
    b = frame[frame.account.eq("own_release")&frame.latency_ms.eq(100)].iloc[0]
    assert (b.submitted,b.known,b.unknown)==(1979,1924,55)
    np.testing.assert_allclose(b.total,82.5,atol=1e-7)
    frame.to_csv(HERE/(name+".csv"),index=False)
    pd.DataFrame(weeks).to_csv(HERE/(name+"_weeks.csv"),index=False)
    print(frame[frame.account.eq("own_release")][["latency_ms","known","unknown","total","gained_slots","displaced_slots"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-timer", action="store_true",
                        help="keep each deadline at original 100ms entry + 15min on the physical market clock")
    args = parser.parse_args()
    name = "release_latency_physical_timer" if args.freeze_timer else "release_latency"
    d = offers(freeze_timer=args.freeze_timer)
    audit = pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","epoch","segment_start"])
    d = d.merge(audit,on="origin_id",validate="one_to_one")
    assert d.signal_ns.is_monotonic_increasing
    d = native_fills(d)
    d.to_parquet(HERE/(name+"_offers.parquet"),index=False)
    report(d,name)


if __name__ == "__main__":
    main()
