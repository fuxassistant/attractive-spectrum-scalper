"""Compare physical age of the latest completed minute to time to exit and first price passage."""
import numpy as np
import pandas as pd
from ledger import HERE,RUN,NS


def main():
    d=pd.read_parquet(HERE/"ledger.parquet")
    m=pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","available_history_minutes","physical_age_s","publication_age_s"])
    d=d.merge(m,on="origin_id",validate="1:1")
    d["support"]=pd.cut(d.available_history_minutes,[-1,0,14,44,59,60],labels=["zero","1_14","15_44","45_59","60"])
    all_rows=[]
    for name,g in [("common",d[d.common]),("all_fixed",d)]:
        for grouping,segments in [("pooled",[("all",g)]),("base",g.groupby("base")),("month",g.groupby(g.date.str[:7])),
                                  ("history",g.groupby("support",observed=True))]:
            for value,h in segments:
                base=h[h.follow.notna()&h.physical_age_s.notna()]
                hit=h[h.y_follow.notna()&h.physical_age_s.notna()&h.follow.notna()]
                duration=(base.exit_ns-base.entry_ns)/NS
                hit_time=(hit.maturity_15_ns-hit.entry_ns)/NS
                assert (duration>=0).all() and (hit_time>=0).all()
                last_age=h.physical_age_s.dropna()
                all_rows.append(dict(account=name,cut=grouping,value=str(value),slots=len(h),
                    minute_age_known=len(last_age),median_minute_age_s=last_age.median() if len(last_age) else np.nan,
                    usable_minutes_median=h.available_history_minutes.median(),known_age_cash=len(base),median_holding_s=duration.median() if len(duration) else np.nan,
                    exit_faster_than_last_token_age=(duration<=base.physical_age_s).sum(),
                    exit_faster_share=(duration<=base.physical_age_s).mean(),
                    known_age_cash_and_hit=len(hit),hit_faster_than_last_token_age=(hit_time<=hit.physical_age_s).sum(),
                    hit_faster_share=(hit_time<=hit.physical_age_s).mean(),median_hit_s=hit_time.median() if len(hit_time) else np.nan))
    pd.DataFrame(all_rows).to_csv(HERE/"input_timing.csv",index=False)


if __name__=="__main__":main()
