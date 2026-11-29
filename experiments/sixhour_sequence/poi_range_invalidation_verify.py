"""Independently confirm outer-boundary triggers, cancel races and stop payments."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from experiments.small_take_player.inputs import book
from experiments.landmark_level_routes.paths import NS,LAT
from .dataset import OUT


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    f=pd.read_parquet(OUT/"poi_range_invalidation.parquet")
    source=pd.read_parquet(OUT/"poi_range_pairs.parquet").query("horizon=='landmark'")
    fifo=pd.concat([pd.read_parquet(p) for p in sorted((OUT/"range_fifo_days").glob("*_pairs.parquet"))],ignore_index=True)
    source=pd.concat([source,fifo[fifo.horizon.eq("landmark")]],ignore_index=True)
    keys=["id","stage","method"]
    d=f.merge(source[keys+["exit"]],on=keys,validate="many_to_one")
    check=d[d.reason.eq("unchanged")]
    np.testing.assert_allclose(check.pnlX,check.base_cash,equal_nan=True)
    np.testing.assert_array_equal(check.endX,check.base_end)
    changed=d[d.reason.eq("outside")]
    assert (changed.stop_signal>=changed.entry).all() and (changed.stop_signal<changed.expiry).all()
    assert (changed.endX==changed.stop_signal+np.where(changed.method.eq("market"),LAT,2*LAT)).all()
    cancel=d[d.reason.eq("other_filled_during_cancel")]
    assert ((cancel.exit>=cancel.stop_signal)&(cancel.exit<cancel.stop_signal+LAT)).all()
    keyed=["id","stage","method"]
    forces=d.pivot(index=keyed,columns="multiple",values="stop_signal")
    far=forces[2].gt(0)
    assert (forces.loc[far,1].gt(0)&forces.loc[far,1].le(forces.loc[far,2])).all()
    dates=np.random.default_rng(62931).choice(sorted(d.day.unique()),size=6,replace=False)
    checked=0
    for day in dates:
        raw=book(day)
        unique=~raw.available_ns.duplicated(keep="last")
        t,b,a=(raw.loc[unique,c].to_numpy() for c in ["available_ns","bid_nano","ask_nano"])
        b=b/NS;a=a/NS
        eligible=d[d.day.eq(day)&d.base_status.isin([1,2])&d.status.ge(0)]
        for _,group in eligible.groupby(["stage","method","multiple","base_status"]):
            for r in group.sample(min(2,len(group)),random_state=2145).itertuples():
                limit=r.expiry
                if r.base_status==2:limit=min(limit,r.exit-(LAT if r.method=="market" else 0))
                first=t.searchsorted(r.entry,"right")-1
                stop=t.searchsorted(limit,"left")
                if r.entry>=limit:
                    assert r.stop_signal==0
                    continue
                move=(b[first:stop]<=r.lower-3*r.multiple+1.e-8 if r.side==1 else
                      a[first:stop]>=r.upper+3*r.multiple-1.e-8)
                triggered=np.flatnonzero(move)
                when=max(int(r.entry),int(t[first+triggered[0]])) if len(triggered) else 0
                assert r.stop_signal==when
                if r.reason=="outside":
                    k=t.searchsorted(r.endX,"right")-1
                    px=b[k] if r.side==1 else a[k]
                    np.testing.assert_allclose(r.pnlX,r.side*(px-r.opening),atol=1e-7)
                checked+=1
    (OUT/"poi_range_invalidation_verification.json").write_text(json.dumps(dict(
        rows=len(d),unchanged_identical=len(check),native_dates=sorted(str(day) for day in dates),
        independently_confirmed_cases=checked,stop_trigger_latency_identities=len(changed),
        other_filled_during_cancel=len(cancel),nested_boundary_order_confirmed=int(far.sum()))),encoding="utf8")


if __name__=="__main__":run()
