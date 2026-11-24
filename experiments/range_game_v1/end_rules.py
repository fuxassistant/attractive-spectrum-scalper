"""Value of ending the game on an observed first exit, with all initial choices unchanged."""
import numpy as np
import pandas as pd
from .run import OUT,cohorts,date_interval

def run():
    slot=pd.read_parquet(OUT/"slots.parquet")
    book=slot[slot.role=="all_active_learned_full"].set_index("episode_id").copy()
    hard=slot[slot.role=="all_active_hard_full"].set_index("episode_id")
    trades=pd.read_parquet(OUT/"trades.parquet").query("role=='all_active_learned_full'").sort_values(["episode_id","exit"])
    first=trades.drop_duplicates("episode_id").set_index("episode_id")
    book["first"]=book.index.map(first.net)
    book.loc[(book.n==0)&book.unknown.eq(0),"first"]=0
    book["hard"]=hard.net
    rules={"first_exit":np.full(len(trades),True),"first_loss":trades.net.lt(0),
           "first_timeout":trades.reason.eq("timeout"),"first_stop":trades.reason.eq("stop")}
    trades["running_net"]=trades.groupby("episode_id").net.cumsum()
    for name,mask in rules.items():
        stopped=trades[mask].drop_duplicates("episode_id").set_index("episode_id").running_net
        book[name]=book.index.map(stopped)
        book[name]=book[name].fillna(book.net)
    rows=[]
    for name,dates in cohorts(book.date).items():
        x=book[book.date.isin(dates)]
        for policy in rules:
            paired=x[[policy,"net"]].notna().all(axis=1)
            delta=x.loc[paired,policy]-x.loc[paired,"net"]
            daily=delta.groupby(x.loc[paired,"date"]).sum()
            lo,hi=date_interval(daily)
            rows.append(dict(cohort=name,rule=policy,total_slots=len(x),unknown=x[policy].isna().sum(),
                known_net=x[policy].sum(),paired_slots=paired.sum(),delta=delta.sum(),lo=lo,hi=hi))
    book.to_parquet(OUT/"end_rule_slots.parquet")
    pd.DataFrame(rows).to_csv(OUT/"end_rules.csv",index=False)

if __name__=="__main__":
    run()
