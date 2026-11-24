"""Which part of the sparse active account comes from admitting times or choosing sides?"""
from pathlib import Path
import numpy as np
import pandas as pd
from release import queue

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
r=pd.read_parquet(RUN/"evaluation/ledger.parquet").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
scores=pd.read_parquet(RUN/"race/predictions.parquet")
p=scores[scores.variant=="race_tree"].set_index("origin_id").loc[r.origin_id].p_follow.to_numpy()
valid=(p>=.55)|(p<=.45);signal=np.select([p>=.55,p<=.45],[1,-1],default=0)
controls={"model":signal,"same_admission_always_invert":-valid.astype(int),"same_admission_always_follow":valid.astype(int),
   "same_admission_always_long":valid*r.side.to_numpy(),"same_admission_always_short":-(valid*r.side.to_numpy()),
   "inversion_recommendations_only":np.where(signal==-1,-1,0),"follow_recommendations_only":np.where(signal==1,1,0)}
outputs=[];wrows=[]
for key,request in controls.items():
    active=queue(r.signal_ns.to_numpy(),r.exit_ns.to_numpy(),request)
    c=np.where(request==1,r.follow.to_numpy(),r.opp.to_numpy());known=active&np.isfinite(c)
    pnl=np.where(known,c,0.)
    daily=pd.Series(pnl).groupby(r.week).sum();equity=np.r_[0.,np.cumsum(pnl)]
    outputs.append(dict(policy=key,requested=np.sum(request!=0),admitted=active.sum(),known=known.sum(),
       unknown=(active&~known).sum(),net=pnl.sum(),mean=pnl.sum()/known.sum(),positive_weeks=(daily>0).sum(),
       without_best=pnl.sum()-daily.max(),max_dd=np.max(np.maximum.accumulate(equity)-equity)))
    wrows.extend(dict(policy=key,week=str(w),net=val) for w,val in daily.items())
out=pd.DataFrame(outputs);out.to_csv(HERE/"released_side_controls.csv",index=False)
pd.DataFrame(wrows).to_csv(HERE/"released_side_weeks.csv",index=False)
print(out.round(2).to_string(index=False))
