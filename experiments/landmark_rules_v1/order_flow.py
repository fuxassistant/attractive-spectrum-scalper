"""Side-oriented wall response at the moment of first contact, before any order."""
import numpy as np
import pandas as pd
from .engine import OUT


def run():
    d=pd.read_parquet(OUT/"contact_values.parquet")
    needed=["trade_buy_5s","trade_sell_5s","add_bid_5s","remove_bid_5s","add_ask_5s","remove_ask_5s","displacement_15s"]
    good=d[[k+"__known" for k in needed]].all(1)
    observed=d.trade_buy_5s+d.trade_sell_5s
    signed=d.side*(d.trade_buy_5s-d.trade_sell_5s)/observed.where(observed>0)
    # Visible additions minus removals on the supporting quote side vs the opposing quote side.
    support=d.side*((d.add_bid_5s-d.remove_bid_5s)-(d.add_ask_5s-d.remove_ask_5s))
    drift=d.side*d.displacement_15s
    known=good & signed.notna()
    cmp=np.select([signed>0,signed<0],["inward","outward"],default="balanced")
    d["trade_flow"]=np.where(known,cmp,"unknown")
    d["book_response"]=np.where(known,np.where(support>0,"support_improves","neutral_or_deteriorates"),"unknown")
    d["movement"]=np.where(known,np.where(drift>0,"inward","flat_or_outward"),"unknown")
    d["room_covers_cost"]=d.room>d.expense
    d["period"]=np.select([d.date<"2026-03",d.date<"2026-08-26",d.date=="2026-08-26"],["feb","train","cal"],default="aug_test")
    rows=[]
    for keys in [["trade_flow","book_response"],["book_response","movement"],["room_covers_cost","movement"]]:
        for key,g in d.groupby(["period",*keys]):
            rows.append(dict(period=key[0],group=" vs ".join(keys),cell=" | ".join(map(str,key[1:])),n=len(g),
                             n_known=g.center.count(),net=g.center.sum(min_count=1),mean=g.center.mean(),positive=(g.center.dropna()>0).mean()))
    pd.DataFrame(rows).to_csv(OUT/"contact_mechanisms.csv",index=False)

if __name__=="__main__": run()
