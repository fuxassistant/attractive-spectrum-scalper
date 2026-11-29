"""Confirm the repeat ledger against the original GRU records and inspect raw BBO examples."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits
from experiments.small_take_player.inputs import book
from experiments.landmark_level_routes.paths import NS,LAT
from .dataset import OUT
from .poi_quote_risk_fit import FLOOR, TARGETS, matrices, fit_probability, to_binary
from .poi_quote_risk_verify import raw_marks


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows=pd.read_parquet(OUT/"poi_repeat_scored.parquet")
    assert rows.id.is_unique
    for _,g in rows.sort_values(["signal","id"]).groupby(["day","origin"]):
        assert np.all(np.diff(g.n)>0)
    first=pd.read_parquet(OUT/"poi_quote_risk_data.parquet").query("stage=='initial'").query("day < @FLOOR")
    joined=pd.concat([first,rows],ignore_index=True)
    fit=np.arange(len(joined))<len(first)
    y=to_binary(joined[TARGETS[0]].to_numpy(),np.nanquantile(first[TARGETS[0]],.9))
    y[~fit]=1.
    p,_=fit_probability(matrices(joined)["main"],y,fit)
    np.testing.assert_allclose(p[~fit],rows.risk,atol=1.e-9,equal_nan=True)
    daily=pd.read_parquet(OUT/"poi_repeat_account_days.parquet")
    old=pd.concat([pd.read_csv(OUT/name) for name in ["historical_daily.csv","forward_adaptive_daily.csv"]],ignore_index=True)
    old=old[(old["mode"]=="gru")&(old.strategy=="frozen")&(old.scope=="all")&old.arm.astype(str).isin(["4","4.0"])]
    comparisons=0
    for entry,gate in [("mechanical","unfiltered"),("gru","returned_q25")]:
        a=daily[(daily.entry==entry)&(daily.scope=="all")&(daily.rule=="none")].set_index("day").sort_index()
        b=old[old.gate.eq(gate)].set_index("day").loc[a.index]
        np.testing.assert_array_equal(a.orders,b.orders)
        np.testing.assert_allclose(a.cash,b.cash,atol=1e-7,equal_nan=True)
        comparisons+=len(a)
    random=pd.read_parquet(OUT/"poi_repeat_random_days.parquet")
    for name,g in random.groupby("entry"):
        actual=daily[(daily.entry==name)&(daily.scope=="all")&(daily.rule=="daily20")].set_index("day")
        np.testing.assert_array_equal(g.veto,actual.loc[g.day,"blocked"])
    repeated=rows[rows.n.gt(1)&rows.prefix_ok&rows.suffix_ok]
    dates=np.random.default_rng(31622).choice(sorted(repeated.day.unique()),size=5,replace=False)
    passage=pd.read_parquet(OUT/"poi_passage_executable.parquet")
    anchors=pd.read_parquet(OUT/"poi_passage_targets.parquet",columns=["id","stage","horizon","radius","signal","side","end"])
    passage=passage.merge(anchors,on=["id","stage","horizon","radius"],validate="one_to_one")
    count=0;boundaries=0;cash_checks=0
    for day in sorted(dates):
        q=book(day)
        arrays=tuple(q[c].to_numpy() for c in ["available_ns","bid_nano","ask_nano","epoch","valid","bid_size","ask_size"])
        g=repeated[repeated.day.eq(day)].sample(frac=1.,random_state=731).head(5)
        for r in g.itertuples():
            for start,prefix in [(r.signal-11*NS,True),(r.signal,False)]:
                b,a=raw_marks(arrays,start+np.arange(101,dtype=np.int64)*LAT)
                mid=(b+a)/2
                result=[np.ptp(mid),np.max(a-b),max(max(a[:-1]-b[1:]),max(a[1:]-b[:-1]))]
                names=["midrange","max_spread","max_100ms_roundtrip_loss"]
                known=[getattr(r,("pre_" if prefix else "post_")+c) for c in names]
                np.testing.assert_allclose(result,known,atol=1e-7)
            b,a=raw_marks(arrays,r.signal+np.arange(3,dtype=np.int64)*LAT)
            paid=a[1]-b[2] if r.side>0 else a[2]-b[1]
            np.testing.assert_allclose([paid,a[1]-b[1]],[r.actual_roundtrip,r.fill_spread],atol=1e-7)
            count+=1
        take=np.r_[np.diff(arrays[0])!=0,True]
        tt,bid,ask=(arr[take] for arr in arrays[:3])
        possible=passage[passage.day.eq(day)&passage.side_state.ge(0)]
        for r in possible.sample(min(20,len(possible)),random_state=941).itertuples():
            i=tt.searchsorted(r.signal,"right")-1
            j=tt.searchsorted(r.end,"right")
            center=(bid[i]+ask[i])/(2*NS)
            up=bid[i+1:j]/NS-center
            down=center-ask[i+1:j]/NS
            positive,negative=(up,down) if r.side>0 else (down,up)
            for values,observed in [(positive,r.executable_plus),(negative,r.executable_minus)]:
                seen=np.flatnonzero(values>=r.radius-1e-8)
                assert (int(tt[i+1+seen[0]]) if len(seen) else -1)==observed
                boundaries+=1
            if r.order_end>0:
                b,a=raw_marks(arrays,np.array([r.signal+LAT,r.order_end],dtype=np.int64))
                pnl=b[1]-a[0] if r.side>0 else b[0]-a[1]
                opposite=b[0]-a[1] if r.side>0 else b[1]-a[0]
                np.testing.assert_allclose([pnl,opposite],[r.net_toward,r.net_away],atol=1e-7)
                cash_checks+=1
    (OUT/"poi_repeat_verification.json").write_text(json.dumps(dict(original_daily_replays=comparisons,
        individual_forecasts_equal_after_poison=len(rows),daily_null_count_rebuilds=len(random),
        native_dates=sorted(str(x) for x in dates),raw_signal_windows=count*2,raw_order_pairs=count,
        raw_tradeable_boundary_stamps=boundaries,raw_symmetric_cash_pairs=cash_checks),indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
