"""Price a pending decision, including failed and missed entries, on one shared account."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .features import OUT
from .delayed import DELAY
from .poc import POC
from .models import encode,forecasts,partition
from .event_models import read,GEOM,FLOW
from .evaluate import ledger,weeks


def run():
    offers=pd.concat([pd.read_parquet(p) for p in sorted(DELAY.glob("*.parquet"))],ignore_index=True)
    baseline=pd.concat([pd.read_parquet(p) for p in sorted(POC.glob("*.parquet"))],ignore_index=True)
    f=offers.merge(baseline,left_on=["uid","bank"],right_on=["uid","kind"],suffixes=("","_original"),validate="one_to_one")
    assert len(f)==len(offers)
    event=read().rename(columns={"side":"brick_side"})
    f=f.merge(event,on=["uid","date","decision_ns"],validate="many_to_one",suffixes=("","_event"))
    f["split"]=f.date.map(partition)
    f["side"]=f.brick_side
    f["norm_dist"]=f.dist/f.unit
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    details=[];account=[];journals=[]
    for bank,g in f.groupby("bank"):
        g=g.sort_values("decision_ns").reset_index(drop=True)
        for column in ("net","impact","efficiency","signed","gap_to_print"):
            for w in (15,60,300):
                g[f"w{w}_{column}"]*=g.aligned
        for column in ("book_now","book10","book60","book_change","vw_gap","vw_lon"):
            g[column]*=g.aligned
        g["now_state"]=3
        for arm in ("fixed","runner"):
            g["now_"+arm+"_cash"]=g["toward_"+arm]
            g["now_"+arm+"_end"]=g["toward_"+arm+"_end"]
        profile=[bank+"_"+k for k in ("dwell","visits","dwell_now","approach")]
        x=encode(g,GEOM+["aligned","dist","norm_dist"]+profile+FLOW)
        for mode in ("now","one","adaptive","recover"):
            ent=g[mode+"_state"].eq(3)
            for arm in ("fixed","runner"):
                cash=mode+"_"+arm+"_cash";end=mode+"_"+arm+"_end"
                p=forecasts(x,g,g[cash].clip(-25,25).to_numpy())
                for split,part in g.groupby("split"):
                    known=part[cash].notna()
                    filled=ent[part.index]&known
                    obs=part.loc[known,cash]
                    entered=part.loc[filled,cash]
                    delayed=part.loc[filled,cash]-part.loc[filled,"now_"+arm+"_cash"]
                    ref=part.loc[~ent[part.index],"now_"+arm+"_cash"]
                    delta=(part[cash]-part["now_"+arm+"_cash"]).groupby(part.week).mean()
                    details.append(dict(bank=bank,mode=mode,arm=arm,split=split,proposed=len(part),known=known.sum(),
                                        filled=filled.sum(),expired=part[mode+"_state"].eq(0).sum(),
                                        ran_to_target=part[mode+"_state"].eq(1).sum(),invalidated=part[mode+"_state"].eq(2).sum(),
                                        no_fill_unknown=part[mode+"_state"].lt(0).sum(),cash_per_offer=obs.mean(),
                                        cash_per_fill=entered.mean(),conditional_benefit=delayed.mean(),
                                        missed_now=ref.mean(),weekly_delta=delta.mean(),
                                        positive_delta_weeks=(delta>1e-8).sum(),weeks=len(delta)))
                active=g.split.ne("train").to_numpy()
                for fit,rank in [("always",np.ones(len(g))),("day",p[:,1]),("week",p[:,2])]:
                    d,tr=ledger(g[active],rank[active],cash,end,sorted(g.loc[active,"date"].unique()))
                    fillmap=pd.Series(ent.to_numpy(),index=g.uid)
                    tr["entered"]=tr.uid.map(fillmap).astype(bool)
                    tr["split"]=tr.date.map(partition);d["split"]=d.date.map(partition)
                    if fit=="day":journals.append(tr.assign(bank=bank,mode=mode,arm=arm))
                    for split,day in d.groupby("split"):
                        trades=tr[tr.split==split]
                        wk=weeks(day);v=wk.net.dropna()
                        count=trades.groupby("date").entered.sum().reindex(day.date,fill_value=0)
                        account.append(dict(bank=bank,mode=mode,arm=arm,fit=fit,split=split,days=len(day),
                                            pending_attempts=len(trades),filled=int(trades.entered.sum()),
                                            entries_per_day=count.mean(),median_count=count.median(),unknown_days=day.unknown.sum(),
                                            weeks=len(wk),known_weeks=len(v),positive_weeks=(v>1e-8).sum(),
                                            median_week=v.median(),worst_week=v.min(),known_days_net=day.net.sum()))
    pd.DataFrame(details).to_csv(OUT/"delayed_opportunities.csv",index=False)
    pd.DataFrame(account).to_csv(OUT/"delayed_accounts.csv",index=False)
    pd.concat(journals,ignore_index=True).to_parquet(OUT/"delayed_deals.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
