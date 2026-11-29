"""Signal-time IOC price collar simulated against the observed same delayed native arrival."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent; RUN=HERE.parent; ARCH=RUN.parent


def main():
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    d=ledger[ledger.common].sort_values(["signal_ns","origin_id"]).copy()
    # Mechanical paid side and initial midpoint are native labels for the common
    # +100 ms book; reconstruct the other BBO side from the integer price grid.
    d["entry_ask"]=np.where(d.side.eq(1),d.entry_price,2*d.entry_mid-d.entry_price)
    d["entry_bid"]=np.where(d.side.eq(-1),d.entry_price,2*d.entry_mid-d.entry_price)
    assert (d.entry_ask>=d.entry_bid).all()
    s=d.side.to_numpy(); predicted={"mechanical":np.ones(len(d),int),"inverse":-np.ones(len(d),int)}
    source=pd.read_parquet(RUN/"tabular/predictions_static.parquet")
    q=source[source.variant.eq("static_break")].set_index("origin_id").loc[d.origin_id]
    predicted["static_cash"]=np.where(np.maximum(q.ev_follow,q.ev_invert)>0,np.where(q.ev_follow>=q.ev_invert,1,-1),0)
    rows=[];weekly=[]
    for policy,action in predicted.items():
        permitted=action!=0
        absolute=s*action
        # Signed adverse change of the side one would have to pay vs executable quote
        # observed when the limit was specified; integer hundredths avoid rounding ties.
        diff=np.where(absolute>0,d.entry_ask-(d.mid+d.x_spread/2),(d.mid-d.x_spread/2)-d.entry_bid)
        ticks=np.round(diff*100).astype(int)
        base=np.select([action==1,action==-1],[d.follow,d.opp],default=0.)
        for tolerance in [1000000,0,10]:
            accepted=permitted&(ticks<=tolerance)
            known=d.follow.notna().to_numpy()&np.isfinite(base)
            realised=np.where(accepted,base,0.)
            dd=d.loc[known,["date","week","session_bucket","base","side"]].copy()
            dd["permit"]=permitted[known];dd["accepted"]=accepted[known];dd["requested_side"]=action[known]
            dd["result"]=realised[known];dd["before"]=base[known]
            # Each starting policy's already-admitted, same-side trades only enter the conditional null.
            rates=dd.groupby(["date","session_bucket","base","side","requested_side"]).accepted.transform("mean")
            dd["null"]=rates*dd["before"]
            rejected=dd.permit&~dd.accepted
            equity=np.r_[0.,dd.result.cumsum()]
            r=dict(policy=policy,cap=("none" if tolerance>1000 else str(tolerance/100)),
                eligible=permitted.sum(),allowed=accepted.sum(),known_traded=int((accepted&known).sum()),
                unknown_traded=int((accepted&~known).sum()),known_rejected=rejected.sum(),
                saved_losses=-dd.loc[rejected,"before"].clip(upper=0).sum(),lost_wins=dd.loc[rejected,"before"].clip(lower=0).sum(),
                before=dd.before.sum(),net=dd.result.sum(),null=dd["null"].sum(),beyond_equal_activity=(dd.result-dd["null"]).sum(),
                max_dd=np.max(np.maximum.accumulate(equity)-equity))
            rows.append(r)
            by=dd.groupby("week").agg(net=("result","sum"),before=("before","sum"),null=("null","sum"),n=("accepted","sum")).reset_index()
            by["policy"]=policy;by["cap"]=r["cap"];weekly.append(by)
    out=pd.DataFrame(rows);out.to_csv(HERE/"ioc_collar.csv",index=False)
    pd.concat(weekly).to_csv(HERE/"ioc_weeks.csv",index=False)
    print(out.round(1).to_string(index=False))


if __name__=="__main__": main()
