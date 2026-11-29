"""Independently verify every causal grid and sample raw-to-feature and Renko prefix clocks."""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, build_clocks, catalog, clock
from .market import MAP, OUT


def verify(day):
    directory = MAP/day
    source = json.loads((directory/"market_receipt.json").read_text())
    s = pd.read_parquet(directory/"seconds.parquet")
    trade = pd.read_parquet(directory/"trades.parquet")
    q = pq.read_table(directory/"quotes.parquet", columns=["available_ns","bid_nano","ask_nano","seg"],
                      use_threads=False)
    t, b, a, seg = (q[k].to_numpy() for k in q.column_names)
    assert (np.diff(t)>0).all()
    grid = s.t.to_numpy()
    j = np.searchsorted(t,grid,side="right")-1
    valid = (j>=0) & (t[j]<=grid) & (grid-t[j]<=15*NS) & (seg[j]>=0)
    np.testing.assert_array_equal(s.seg>=0,valid)
    np.testing.assert_array_equal(s.bbo_asof_ns,np.where(valid,t[j],-1))
    np.testing.assert_array_equal(s.bid,np.where(valid,b[j]/NS,np.nan))
    np.testing.assert_array_equal(s.ask,np.where(valid,a[j]/NS,np.nan))
    assert not (s.entry & (~valid | (grid-s.bbo_asof_ns>NS))).any()
    assert (s.entry_native==s.entry).all()
    assert (s.entry_spot==(s.entry & s.previous_spot_minute_seen)).all()

    tt, px, qty = (trade[k].to_numpy() for k in ("ts_recv","price","size"))
    assert np.all(np.diff(tt)>=0) and np.all(qty>0) and (px>0).all()
    errors = []
    for hm in ("08:45","12:15","14:45","18:30"):
        cut = clock(day,hm,"UTC")
        i = grid.searchsorted(cut)
        for window in (60,300,1800,"lon"):
            lower = clock(day,"08:00","Europe/London") if window=="lon" else cut-window*NS
            left = np.searchsorted(tt,lower,side="left" if window=="lon" else "right")
            right = np.searchsorted(tt,cut,side="right")
            xx, weight = px[left:right],qty[left:right]
            mean = np.average(xx,weights=weight) if len(xx) else np.nan
            sd = np.sqrt(np.average((xx-mean)**2,weights=weight)) if len(xx) else np.nan
            actual = s.loc[i,[f"vw{window}",f"sd{window}"]].to_numpy(dtype=float)
            np.testing.assert_allclose(actual,[mean,sd],rtol=0,atol=1e-5,equal_nan=True)
            if np.isfinite(mean): errors.append(np.max(np.abs(actual-[mean,sd])))
    # Recompile a partial raw quote tape. Any future-dependent POI confirmation
    # would be visible as a mismatch for the already published zone or brick.
    cutoff = clock(day,"12:15","UTC")
    end = t.searchsorted(cutoff,"right")
    bb,zz = build_clocks(t[:end],b[:end],a[:end],seg[:end])
    for name,prefix in (("bricks",bb),("zones",zz)):
        full = pd.read_parquet(directory/(name+".parquet"))
        pd.testing.assert_frame_equal(full.loc[full.t<=cutoff].reset_index(drop=True),
                                      prefix.reset_index(drop=True))
    return dict(day=day,symbol=source["symbol"],raw_sha256=source["sha256"],
                raw_member=source["member"],checked_grid_seconds=len(grid),prefix_cutoff_utc=pd.Timestamp(cutoff,tz="UTC").isoformat(),
                prefix_bricks=len(bb),prefix_zones=len(zz),checked_vwap_sd_windows=16,
                max_vwap_sd_discrepancy=max(errors,default=0),raw_l3_prefix_matches=source["v2_prefix_groups_matched"],
                native_updates=len(t),trade_prints=len(tt))


def historical_reference_clock():
    """Identify the spot minute consulted by the original admission on actual parent times."""
    chosen = pd.read_parquet(CACHE.parent/"decisions.parquet", columns=["decision_ns","policy"])
    decisions = chosen.loc[chosen.policy.eq("joint_favorable"), "decision_ns"].to_numpy()
    counts = dict(admitted_quarter_hours=0, previous_minute=0, same_minute=0,
                  selected_quarter_hours=0, selected_previous_minute=0)
    for row in catalog():
        path = ROOT/"features"/row["key"]/"features.parquet"
        features = pq.read_table(path,columns=["available_ns","t_ns"]).to_pandas()
        seconds = pd.read_parquet(CACHE/row["date"]/"seconds.parquet",columns=["t","entry"])
        slots = seconds.loc[seconds.entry & seconds.t.mod(900*NS).eq(0),"t"].to_numpy()
        used = features.available_ns.to_numpy().searchsorted(slots,side="right")-1
        assert np.all(used>=0)
        lag = slots//(60*NS) - features.t_ns.to_numpy()[used]//(60*NS)
        selected = np.isin(slots,decisions)
        counts["admitted_quarter_hours"]+=len(slots)
        counts["previous_minute"]+=int(sum(lag==1))
        counts["same_minute"]+=int(sum(lag==0))
        counts["selected_quarter_hours"]+=int(sum(selected))
        counts["selected_previous_minute"]+=int(sum((lag==1)&selected))
    assert counts["admitted_quarter_hours"]==counts["previous_minute"]
    assert counts["selected_previous_minute"]==len(decisions)
    return counts


if __name__ == "__main__":
    sources = json.loads((OUT/"sources.json").read_text())
    results=[verify(r["date"]) for r in sources]
    (OUT/"market_verification.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    (OUT/"historical_reference_clock.json").write_text(json.dumps(historical_reference_clock(),indent=2),encoding="utf8")
    print("verified",len(results),"dates,",sum(r["checked_grid_seconds"] for r in results),"grid seconds")
