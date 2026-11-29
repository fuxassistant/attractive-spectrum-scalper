"""Verify organizer parity, independent signal ordering and campaign cash on recorded attempts."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE, NS
from .series import BASE, OUT


def main():
    p=pd.read_parquet(OUT/"series_paths.parquet")
    a=pd.read_parquet(OUT/"series_attempts.parquet")
    f=pd.read_parquet(BASE/"fills.parquet")
    key=["episode_id","latency_ms"]
    common=p[p.arm=="once"].merge(f[key+["pnl"]],on=key,validate="one_to_one")
    np.testing.assert_allclose(common.cash,common.pnl,equal_nan=True)
    assert not p.duplicated(key+["arm"]).any()
    for _,g in common.groupby(["date","latency_ms"]):
        assert (np.diff(g.visit_ns.sort_values())>900*NS).all()
    assert p.groupby(key).arm.nunique().eq(p.arm.nunique()).all()
    known=a[a.outcome.isin(["stop","target","timer"])]
    assert (known.signal_ns < known.fill_ns).all() and (known.out_ns>=known.fill_ns).all()
    assert (known.out_ns<=known.visit_ns+901*NS).all()
    by=a.groupby(key+["arm"]).increment.sum(min_count=1).rename("extra")
    q=p.join(by,on=key+["arm"])
    mask=q.cash.notna()
    np.testing.assert_allclose(q.loc[mask,"cash"],(q.first_cash+q.extra.fillna(0.))[mask],atol=1.e-8)
    a=a.merge(f[key+["width","paid","side","exit_ns"]],on=key,suffixes=("","_initial"),validate="many_to_one")
    risk=np.maximum(.3,a.width*.5)
    assert ((a["size"]*risk-a.start_cash)<=7*risk+1.e-8).all()
    checked=0
    for date,g in a[(a.arm=="retest_semantic")&(a.attempt==2)].sample(n=120,random_state=19).groupby("date"):
        s=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","bid","ask"])
        mid=(s.bid+s.ask)*.5
        for r in g.itertuples():
            z=(mid[(s.t>r.exit_ns)&(s.t<=r.signal_ns)].to_numpy()-r.paid)*r.side_initial/max(.3,r.width*.5)
            far=np.flatnonzero(np.abs(z)>=.5-1.e-8)[0]
            touch=far+1+np.flatnonzero(np.abs(z[far+1:])<=.25+1.e-8)[0]
            assert touch<len(z)-3 and np.all(r.signal*z[-3:]>=.25-1.e-8)
            assert r.side==r.side_initial*r.signal
            checked+=1
    source=[BASE/"fills.parquet",BASE/"single_paths.parquet",BASE/"forecast_index.parquet"]
    sums={}
    for path in source:
        with path.open("rb") as file:
            sums[str(path)]=hashlib.file_digest(file,"sha256").hexdigest()
    receipt=dict(series_paths=len(p),branch_attempt_rows=len(a),known_retry_legs=len(known),
                 original_cash_rows=len(common),independent_truncated_retests=checked,
                 checks=["paired origins","15-minute slots","budget at order","integer size","recorded cash",
                         "fill chronology","early wall departure, retest and confirmation"],sha256=sums)
    assert np.equal(a["size"],a["size"].astype(int)).all()
    (OUT/"series_audit.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
