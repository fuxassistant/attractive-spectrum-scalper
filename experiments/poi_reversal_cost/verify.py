import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .build import OUT,PARENT
from .replay import NAMES,detect


def run():
    f=pd.read_parquet(OUT/"signals.parquet")
    r=pd.read_parquet(OUT/"risk.parquet")
    old=pd.read_parquet(PARENT/"distances.parquet")
    r2=old[old.radius.eq(2)].set_index("event_id").loc[r.id]
    assert np.array_equal(r.status.eq("RETURN"),r2.clock_result.eq("RETURN"))
    assert np.array_equal(r.status.eq("NO_RETURN"),r2.clock_result.eq("NO_RETURN"))
    ref=pd.read_parquet(PARENT/"management_paths.parquet")
    cap=pd.read_parquet(OUT/"caps.parquet")
    rel=cap[cap.cap.eq(2)].merge(ref[ref.radius.eq(2)],left_on="id",right_on="event_id",validate="one_to_one")
    assert len(rel)==len(ref[ref.radius.eq(2)])
    np.testing.assert_allclose(rel.pnl,rel.lip_pnl,equal_nan=True)
    for col in ["signal","common_end","trail_end","lip_end"]:
        assert pd.api.types.is_integer_dtype(f[col])
    assert not f.duplicated(["id","mode","radius"]).any()
    for arm in ("common","trail","lip"):
        known=f[arm].notna()
        assert (f.loc[known,arm+"_end"]>f.loc[known,"signal"]).all()
    actual=f.query("split=='test' and bank=='clock' and radius==4")
    selected=np.random.default_rng(804905).choice(sorted(actual.day.unique()),4,replace=False)
    parent=pd.read_parquet(PARENT/"events.parquet").set_index("event_id")
    validated=0
    for day in selected:
        raw,t,b,a,seg=tape(day)
        mid=(b+a)/20.
        for event_id,rows in actual[actual.day==day].groupby("id"):
            e=parent.loc[event_id]
            i=index_at(raw,t,seg,e.depart_ns)
            for row in rows.itertuples():
                last=index_at(raw,t,seg,row.signal)+1
                z=e.depart_side*(mid[i:last]-e.center)
                ix,peak,elapsed,eff=detect(t[i:last],z,seg[i:last],0,len(z),int(e.depart_ns),4.)
                k=NAMES.index(row.mode)
                assert ix[k]>=0 and max(e.depart_ns,t[i+ix[k]])==row.signal
                np.testing.assert_allclose([peak[k],elapsed[k],eff[k]],[row.peak,row.seconds,row.eff])
                validated+=1
    receipt=dict(archived_labels=len(r),archived_payoffs=len(rel),unique_signals=len(f),prefix_dates=list(selected),
                 truncated_signals=validated)
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
