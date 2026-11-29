"""Delete the entire future quote and print suffix at real reactive decisions on four weeks."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from .features import OUT,NS,trades_source
from .organizer import DEST
from .rescue import RESCUE,track,state
from .active_break import ACTIVE,duplicates,trigger


def clip(data,stamp):
    raw,t,b,a,s=data
    i=np.searchsorted(raw,stamp,"right");j=np.searchsorted(t,stamp,"right")
    return raw[:i],t[:j],b[:j],a[:j],s[:j]


def run():
    c=pd.read_json(OUT/"edge_visual"/"case_index.json",convert_dates=False)
    results=[]
    for case in c.itertuples():
        d=case.date;data=tape(d);events=pd.read_parquet(DEST/(d+".parquet")).set_index("uid")
        rs=pd.read_parquet(RESCUE/(d+".parquet"));ac=pd.read_parquet(ACTIVE/(d+".parquet"));dp,pack,count=duplicates(d)
        tr=pd.read_parquet(trades_source(d),columns=["ts_recv","size","side"]);tt=tr.ts_recv.to_numpy()
        size=tr["size"].to_numpy().astype(float);ag=tr.side.map({65:-1.,66:1.,78:0.}).to_numpy()
        volume=np.r_[0.,size.cumsum()];signed=np.r_[0.,(size*ag).cumsum()]
        cand=rs[(rs.bounce_signal>0)&(rs.bounce_signal<rs.horizon)&rs.base.notna()].copy()
        cand["distance"]=(cand.decision_ns-case.decision_ns).abs();r=cand.sort_values(["distance","tag"]).iloc[0];o=events.loc[r.uid]
        full=track(*data,r.decision_ns,r.side,r.horizon,r.unit)
        for ix,stage in enumerate(("dip","bounce")):
            decision=int(full[-2][ix]);partial=clip(data,decision);past=track(*partial,r.decision_ns,r.side,r.horizon,r.unit)
            assert past[-2][ix]==decision and full[-1][ix]==past[-1][ix]
            args=(decision,r.decision_ns,r.side,full[0],r.unit,full[-1][ix],o.dwell_center,o.volume_center)
            f=state(data,tt,volume,signed,*args);pr=np.searchsorted(tt,decision,"right")
            p=state(partial,tt[:pr],volume[:pr+1],signed[:pr+1],*args)
            np.testing.assert_allclose(list(f.values()),list(p.values()),equal_nan=True)
            results.append(dict(date=d,case=case.case_id,experiment="rescue",stage=stage,uid=r.uid,origin=int(r.decision_ns),
                                signal=decision,fields=len(f),post_quote_rows_removed=len(data[0])-len(partial[0]),
                                post_prints_removed=int(len(tt)-pr),identical=True))
        for mark in ("mid","whole"):
            cand=ac[(ac.mark==mark)&(ac.basis=="half_usd")&(ac.state==1)].copy()
            cand["distance"]=(cand.decision_ns-case.decision_ns).abs();r=cand.sort_values("distance").iloc[0];o=events.loc[r.uid]
            now=int(r.decision_ns);dec=int(r.trigger);until=min(now+30*NS,int(r.deadline))
            z=clip(data,dec);j=np.searchsorted(dp,dec,"right");args=(now,until,o.mid,r.step,mark=="whole")
            a=trigger(*data,dp,pack,*args);b=trigger(*z,dp[:j],pack[:j],*args)
            assert a==b and a[:3]==(1,dec,r.activate_side)
            fixture=pd.read_parquet(ACTIVE/"states"/(d+".parquet"));row=fixture[(fixture.uid==r.uid)&(fixture.mark==mark)&(fixture.basis=="half_usd")].iloc[0]
            n=np.searchsorted(tt,dec,"right")
            f=state(z,tt[:n],volume[:n+1],signed[:n+1],dec,now,r.activate_side,o.mid,r.unit,0.,o.dwell_center,o.volume_center)
            np.testing.assert_allclose(list(f.values()),row[list(f)].to_numpy(dtype=float),equal_nan=True)
            results.append(dict(date=d,case=case.case_id,experiment="first_break",stage=mark,uid=r.uid,origin=now,signal=dec,
                                fields=len(f),post_quote_rows_removed=len(data[0])-len(z[0]),post_prints_removed=int(len(tt)-n),identical=True))
    (OUT/"reactive_prefix_audit.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__=="__main__":run()
