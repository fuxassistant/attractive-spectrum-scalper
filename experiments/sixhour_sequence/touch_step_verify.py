"""Confirm every second-leg decision time against the first race and independently replay a native sample."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .dataset import OUT


def run():
    new=pd.read_parquet(OUT/"touch_recentered_races.parquet")
    original=pd.read_parquet(OUT/"mirror_paths.parquet",columns=["id","deadline","side"]).rename(columns={"side":"origin_side"})
    edges=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge' and radius in [1,3] and status>0")
    edges=edges[["id","radius","cross","status"]].rename(columns={"radius":"step","cross":"checkpoint","status":"first"})
    g=new.merge(edges,on=["id","step"],validate="many_to_one").merge(original,on="id",validate="many_to_one")
    assert len(g)==5*len(edges) and len(g)==len(new)
    assert (g.signal==g.checkpoint).all() and (g.side==g.origin_side*np.where(g["first"]==1,1,-1)).all()
    days=sorted(np.random.default_rng(201126).choice(g.day.unique(),8,replace=False))
    checked=0
    for day in days:
        raw,t,b,a,seg=tape(day)
        keep=np.r_[t[1:]!=t[:-1],True];t,b,a,seg=(x[keep] for x in (t,b,a,seg))
        m=(b+a)/20.
        for r in g[g.day.eq(day)].itertuples():
            i=index_at(raw,t,seg,r.signal);end=t.searchsorted(r.deadline,"left")
            assert abs(m[i]-r.price)<1e-8
            z=r.side*(m[i:end]-m[i])
            hit=np.flatnonzero((abs(z)>=r.radius-1e-8)|(seg[i:end]!=seg[i]))
            if len(hit):
                j=i+hit[0]
                status=(1 if z[hit[0]]>0 else 2) if seg[j]==seg[i] else -1
            else:
                last=index_at(raw,t,seg,r.deadline-1)
                status=0 if last>=i and seg[last]==seg[i] else -1
            assert status==r.status
            if r.end>=0:
                f0=index_at(raw,t,seg,r.signal+LAT);f1=index_at(raw,t,seg,r.end)
                c=(b[f1]-a[f0])/10. if r.side>0 else (b[f0]-a[f1])/10.
                np.testing.assert_allclose(r.continuation,c,atol=1e-8)
            checked+=1
    (OUT/"touch_steps_verification.json").write_text(json.dumps(dict(all_origins=len(edges),all_forecasts=len(g),
        native_dates=days,independent_second_races=checked,exact_stamps_and_side=True),indent=2),encoding="utf8")


if __name__=="__main__":run()
