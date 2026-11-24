"""Rebuild native opposite bricks for every requested race trade reversed within 500ms."""
import numpy as np
import pandas as pd
from ledger import HERE, OLD, RESEARCH, NS
from visual import module


def main():
    source = pd.read_parquet(HERE/"release_latency_offers.parquet")
    elapsed = (source.flip_ns-source.signal_ns) / NS
    cases = source[elapsed.between(0,.5)]
    assert len(cases) == 6
    lookup = module("weekly_latency_raw_tape", RESEARCH/"gc_break_risk_20261124/atlas/build_atlas.py")
    lookup.NATIVE = lookup.native.replay.source_catalog()
    first = pd.read_csv(OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
    checks = []
    for r in cases.itertuples():
        tape,runs = lookup.tape(r.utc_date,r.date)
        lo,hi = runs[r.segment_start]
        time = tape["available_ns"][lo:hi]
        bid = tape["bid_nano"][lo:hi]
        ask = tape["ask_nano"][lo:hi]
        mid = (bid+ask)//2
        step = int(r.scale*NS)
        zero = int(first.loc[(r.date,r.symbol)])
        anchor = np.flatnonzero((mid-zero)%step==0)[0]
        bricks = np.asarray(lookup._crossings(mid[anchor:],step,2))[:-1]
        stamp = time[anchor+bricks[:,0]]
        selected = bricks[stamp==r.signal_ns,3]
        assert len(selected) == 1 and selected[0] == r.side
        opposite = stamp[(stamp>r.signal_ns)&(bricks[:,3]==-r.side)][0]
        assert r.flip_ns == opposite
        for ms in (50,100,200,500):
            entry = r.signal_ns + ms*10**6
            close = max(entry,int(opposite))+ms*10**6
            if close>r.support_end_ns:
                continue
            assert close == getattr(r,"close_"+str(ms))
            positions = np.searchsorted(time,[entry,close],side="right")-1
            e,x = positions
            realized = (bid[x]-ask[e])/NS if r.signed_side==1 else (bid[e]-ask[x])/NS
            np.testing.assert_allclose(realized,getattr(r,f"cash_{ms}"),atol=1e-9)
            checks.append(dict(origin_id=r.origin_id,week=r.week,
                               flip_ms=(opposite-r.signal_ns)/10**6,latency_ms=ms,
                               cash=realized,admitted=getattr(r,f"used_{ms}"),
                               pending_when_flipped=(opposite<entry)))
    pd.DataFrame(checks).to_csv(HERE/"release_latency_preentry_checks.csv",index=False)
    print(len(cases),"native physical reversals and",len(checks),"fill pairs verified")


if __name__ == "__main__":
    main()
