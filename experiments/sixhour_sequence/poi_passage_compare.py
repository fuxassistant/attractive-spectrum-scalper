"""Match starting decisions across horizons and compare high-risk and normal activity."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .dataset import OUT
from .poi_quote_risk_fit import FLOOR,TARGETS


def leg_summary():
    leg=pd.read_parquet(OUT/"poi_quote_legs.parquet")
    prior=pd.read_parquet(OUT/"mirror_paths.parquet",columns=["id","pnl4"])
    visits=pd.read_parquet(OUT/"touch_prefixes.parquet",columns=["id","contact_state"])
    race=pd.read_parquet(OUT/"touch_races.parquet")
    touch=race[race.anchor.eq("actual_mid")&race.radius.eq(3)][["id","status","continuation","recoil"]]
    leg=leg.merge(prior,on="id",validate="many_to_one").merge(visits,on="id",validate="many_to_one")
    leg=leg.merge(touch,on="id",validate="many_to_one",how="left")
    rows=[]
    for stage,f in leg.groupby("stage"):
        for split,g in [("full_history",f),("all_post_march",f[f.day.ge(FLOOR)]),*list(f.groupby("split"))]:
            v=g[g.aligned&g.balance.notna()]
            slices={"all":np.ones(len(v),bool),"one_side_static_or_opposite":v.smallest_side.le(1.e-8),
               "at_most_one_tick":v.smallest_side.le(.1+1.e-8),"below_half_mid":v.balance.lt(.5-1.e-8),
               "below_three_quarters":v.balance.lt(.75-1.e-8),"both_at_least_three_quarters":v.balance.ge(.75-1.e-8)}
            for name,mask in slices.items():
                h=v[mask]
                rows.append(dict(stage=stage,split=split,group=name,total=len(g),aligned=len(v),events=len(h),
                    days=h.day.nunique(),median_move=h.mid_move.median(),median_small_side=h.smallest_side.median(),
                    median_balance=h.balance.median(),p05_balance=h.balance.quantile(.05),p95_balance=h.balance.quantile(.95),
                    received_original_return=(h.loc[h.contact_state.ge(0),"contact_state"].mean() if stage=="initial" else np.nan),
                    cash_to_area=(h.pnl4.mean() if stage=="initial" else np.nan),
                    continued_first=(h.loc[h.status.isin([1,2]),"status"].eq(1).mean() if stage=="touch" else np.nan),
                    continue_cash=(h.continuation.mean() if stage=="touch" else np.nan)))
    pd.DataFrame(rows).to_csv(OUT/"poi_quote_legs_summary.csv",index=False)


def run():
    p=pd.read_parquet(OUT/"poi_passage_predictions.parquet")
    p=p[p.model.eq("poi_flow")]
    t=pd.read_parquet(OUT/"poi_passage_targets.parquet")
    q=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    q=q[q.target.eq(TARGETS[0]) & q.model.eq("main") & q.cadence.eq("frozen") & q.day.ge(FLOOR)]
    q=q[["id","stage","p","gate"]].dropna().copy()
    q["high"]=q.p.gt(q.gate)
    now=t[t.day.ge(FLOOR)].merge(q[["id","stage","high"]],on=["id","stage"],validate="many_to_one")
    stress=[]
    for key,s in now[now.state.ge(0)].groupby(["stage","horizon","radius","high"]):
        seen=s.state.gt(0)
        stress.append(dict(zip(["stage","horizon","radius","high"],key))|dict(n=len(s),days=s.day.nunique(),
            any_rate=seen.mean(),both_rate=s.state.ge(3).mean(),both_conditional=s.loc[seen,"state"].ge(3).mean(),
            positive_first=s.loc[seen,"state"].isin([1,3]).mean()))
    pd.DataFrame(stress).to_csv(OUT/"poi_passage_risk_groups.csv",index=False)
    result=[]
    for (stage,rad),part in p.groupby(["stage","radius"]):
        for first,other in [("sec30","brick6"),("sec120","brick6"),("sec600","brick12"),("sec120","landmark")]:
            one=part[part.horizon.eq(first)].set_index(["task","id"])[["actual","p"]]
            two=part[part.horizon.eq(other)].set_index(["task","id"])[["actual","p"]]
            tie=one.join(two,how="inner",lsuffix="_1",rsuffix="_2").dropna()
            for target,g in tie.groupby(level="task"):
                if target=="plus_first_given_hit":
                    np.testing.assert_array_equal(g.actual_1,g.actual_2)
                entry=dict(stage=stage,radius=rad,wall=first,other=other,task=target,matched=len(g))
                for tag,i in [("wall",1),("other",2)]:
                    y=g["actual_"+str(i)].to_numpy()
                    pred=g["p_"+str(i)].to_numpy()
                    entry[tag+"_rate"]=y.mean()
                    entry[tag+"_auc"]=roc_auc_score(y,pred) if len(np.unique(y))>1 else np.nan
                result.append(entry)
    pd.DataFrame(result).to_csv(OUT/"poi_passage_same_origins.csv",index=False)
    leg_summary()


if __name__=="__main__":run()
