"""Decompose the predeclared sparse confidence rule and expose its reservation dependence."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent; RUN=HERE.parent
ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
p=pd.read_parquet(HERE/"predictions.parquet")
d=p[p.variant.eq("signal_postfill_race")].merge(ledger,on="origin_id",validate="one_to_one")
d["choice"]=np.select([d.p_follow>=.55,d.p_follow<=.45],[1,-1],default=0)
d["chosen"]=np.select([d.choice==1,d.choice==-1],[d.follow,d.opp],default=0.)
d["period"]=pd.cut(pd.to_datetime(d.week),bins=pd.to_datetime(["2025-11-02","2026-01-04","2026-03-29","2026-06-28","2026-09-06"]),
                   labels=["NovDec","JanMar","AprJun","JulAug"],ordered=True)
groups=[]
for queue,pool in [("common",d[d.common]),("four_independent",d)]:
    for mask,g in [("all",pool),("confidence55",pool[pool.choice!=0])]:
        sets=[("total","all",g)]
        for field in ["base","session_bucket","period"]:
            sets.extend((field,str(v),h) for v,h in g.groupby(field,observed=True))
        for field,v,h in sets:
            supported=h[h.follow.notna()]
            groups.append(dict(queue=queue,subset=mask,dimension=field,value=v,n=len(h),known=len(supported),
                follows=int((supported.choice==1).sum()),inverts=int((supported.choice==-1).sum()),
                chosen=supported.chosen.sum(),same_follow=supported.follow.sum(),same_inverse=supported.opp.sum(),
                same_long=supported.long.sum(),same_short=supported.short.sum()))
pd.DataFrame(groups).to_csv(HERE/"confidence_cohorts.csv",index=False)
