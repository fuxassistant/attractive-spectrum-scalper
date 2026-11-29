"""Price a target against entry-side quote and structural risk, preserving two feasible exit rules."""
import json
import pandas as pd
import numpy as np
from . import tape
from experiments.landmark_rules_v1 import engine,context


def target_fraction(lo,hi,side,bid,ask,ratio):
    """Center unless the attainable net payoff requires an extension; cap at the original far wall."""
    width=hi-lo
    entry=ask if side==1 else bid
    exit_mark=bid if side==1 else ask
    near=lo if side==1 else hi
    stop=near-side*.12*width
    if side*(exit_mark-stop)<=0:
        return None
    risk=side*(entry-stop)+engine.FEE
    # Prices here are on the executable liquidation side. Nominal risk can be exceeded at the fill.
    need=engine.FEE+max(.1,ratio*risk)
    required=entry+side*need
    target=max(.5,side*(required-near)/width)
    if target>1.+1e-10:
        return None
    return min(1.,target)


def run():
    out=tape.OUT
    data=pd.read_parquet(out/"opportunities.parquet")
    rows=[]
    for path in tape.day_paths():
        part=data[data.date==path.name]
        d=context.load_day(path.resolve())
        for r in part.itertuples():
            i=d["t_ns"].searchsorted(r.anchor_ns-engine.SECOND)
            q=tape.quote_window(d,i)
            for gate,j in [("now",r.touch_offset),("wait",r.response_offset)]:
                for ratio in (0.,.5,1.):
                    fraction=None
                    net=0.
                    unknown=j<0 and r.wait_state=="gap"
                    if j>=0:
                        fraction=target_fraction(r.B,r.C,r.side,q[0][j],q[1][j],ratio)
                        if fraction is not None:
                            legs,unknown=engine.simulate(*q,r.B,r.C,.22,False,fraction,.12,120,False,False,j,r.side)
                            net=sum(v[8] for v in legs)
                    rows.append(dict(date=r.date,anchor_ns=r.anchor_ns,gate=gate,ratio=ratio,
                         sent=fraction is not None,fraction=fraction,net=np.nan if unknown else net,
                         plain=r.now_net if gate=="now" else r.wait_net,unknown=int(unknown)))
    f=pd.DataFrame(rows)
    f["period"]=np.select([f.date<"2026-03",f.date<"2026-08-26",f.date=="2026-08-26",f.date>"2026-08-28"],
                          ["feb","train","cal","forward"],default="aug")
    rows=[]
    for key,g in f.groupby(["period","gate","ratio"]):
        known=g.net.notna()
        paired=known & g.plain.notna() & g.sent
        delta=g.net[paired]-g.plain[paired]
        rows.append(dict(period=key[0],gate=key[1],ratio=key[2],contacts=len(g),sent=g.sent.sum(),
                         known_orders=(g.sent&known).sum(),unknown=g.unknown.sum(),net=g.net.sum(),winners=g.net.gt(0).sum(),
                         extended_target=g.fraction.gt(.5+1e-7).sum(),paired=paired.sum(),target_delta=delta.sum()))
    pd.DataFrame(rows).to_csv(out/"target_room.csv",index=False)
    f.to_parquet(out/"target_room.parquet",index=False)
if __name__=="__main__":run()
