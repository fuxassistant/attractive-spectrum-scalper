"""Two weekly cash probes after an actually observed price contact."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
NS=10**9
FIELDS=["scale","confirmation","side","touch_side","relative_to_origin","x_spread","contact_spread",
    "log_seconds","move_usd","ln_volume","ln_effort","early_flow","late_flow","signed_flow",
    "late_share","contact_vwap_dist","contact_day_dist","x_contracts_per_dollar","x_effort_change",
    "x_nearest_hist_ahead","x_nearest_hist_behind","london","america","overlap"]


def load():
    meta=pd.read_parquet(DATA/"meta.parquet")
    actions=pd.read_parquet(HERE/"actions.parquet")
    a=np.load(DATA/"arrays.npz")
    np.testing.assert_array_equal(a["origin_id"],meta.origin_id)
    meta["p_aux"]=a["p_break"]
    old=HERE.parents[1]/"gc_session_trend_20261124/data/opportunities.parquet"
    extras=pd.read_parquet(old,columns=["origin_id","x_contracts_per_dollar","x_effort_change",
                                        "x_nearest_hist_ahead","x_nearest_hist_behind"])
    z=meta.merge(actions,on="origin_id",validate="one_to_one").merge(extras,on="origin_id",validate="one_to_one")
    z["confirmation"]=z.family.str[-1].astype(int)
    z["base"]=z.scale.astype(str)+"/"+z.family
    z["log_seconds"]=np.log1p(z.speed_s)
    z["ln_volume"]=np.log1p(z.volume)
    z["ln_effort"]=np.log1p(z.contracts_per_dollar)
    for flag,bucket in [("overlap","london_america"),("america","america"),("london","london")]:
        z[flag]=z.session_bucket.eq(bucket).astype(int)
    z["priority"]=3-z.confirmation+2*z.scale.eq(2).astype(int)
    z["edge"]=(z.breakout-z.fade)/2
    z["cost"]=-(z.breakout+z.fade)/2
    return z


def reserve(z,clock,end_clock,timeout):
    records=[]
    busy=-1
    for row in z.itertuples():
        stamp=getattr(row,clock)
        if stamp<busy: continue
        records.append(row.origin_id)
        end=getattr(row,end_clock)
        busy=end if end>=stamp else stamp+timeout
    return np.array(records,dtype=np.int64)


def learn(z):
    folds=json.loads((DATA/"folds.json").read_text())
    # One decision per physical contract/event publication. Tie resolution only
    # uses initial published mechanic priority and timestamp.
    contact=z[z.first_ns.ge(0)].sort_values(["first_ns","symbol","priority","signal_ns","origin_id"])
    contact=contact.drop_duplicates(["symbol","first_ns"]).copy()
    result=[]
    with threadpool_limits(1):
        for f in folds:
            week=f["fold_id"]
            tr=contact[(contact.signal_ns<f["train_end_ns"]) & contact.contact_exit_ns.ge(0) &
                       contact.contact_exit_ns.lt(f["train_end_ns"])]
            ev=contact[contact.fold_id.eq(week)].copy()
            assert len(tr)>100 and tr.contact_exit_ns.max()<ev.first_ns.min()
            cut=tr.groupby("base").p_aux.median()
            ev["high_break"]=ev.p_aux.gt(ev.base.map(cut))
            for variant,cols in [("state",FIELDS),("state_break",FIELDS+["p_aux"])]:
                for label in ["edge","cost"]:
                    forest=HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=7,
                        min_samples_leaf=55,l2_regularization=8.,learning_rate=.07,
                        early_stopping=False,random_state=172)
                    target=tr[label].clip(-12,12) if label=="edge" else tr[label].clip(0,4)
                    weight=1/tr.groupby(["date","base"]).origin_id.transform("count")
                    forest.fit(tr[cols],target,sample_weight=weight/weight.mean())
                    ev[variant+"_"+label]=forest.predict(ev[cols])
            result.append(ev)
            if week%12==0: print("post-contact weekly",week,flush=True)
    return pd.concat(result).sort_values(["first_ns","priority","signal_ns"])


def summarize(g,action,name,queue):
    g=g.copy()
    if queue=="open":
        g["action"]=action
        g=g[g.action.ne(0)]
        ids=reserve(g,"first_ns","contact_exit_ns",301*NS)
        g=g[g.origin_id.isin(ids)]
        a=g.action.to_numpy()
    else:
        ids=reserve(g,"first_ns","contact_exit_ns",301*NS)
        g["action"]=action
        g=g[g.origin_id.isin(ids)]
        a=g.action.to_numpy()
    g["realized"]=np.where(a>0,g.breakout,np.where(a<0,g.fade,0))
    g["active"]=a!=0
    g["buy"]=a>0
    g["sell"]=a<0
    g["known"]=g.breakout.notna()
    if len(g)==0: return []
    ok=g[g.known].copy()
    keys=["date","session_bucket","base","touch_side"]
    groups=ok.groupby(keys,observed=True)
    ok["null"]=groups.buy.transform("mean")*ok.breakout+groups.sell.transform("mean")*ok.fade
    nulls=ok.set_index("origin_id").null
    g["null"]=g.origin_id.map(nulls)
    records=[]
    for period,sub in [("all",g),*g.groupby("fold_id")]:
        s=sub[sub.known & sub.active]
        observed=sub[sub.known]
        series=np.r_[0.,observed.realized.cumsum()]
        records.append(dict(period=period,policy=name,queue=queue,slots=len(sub),admitted=sub.active.sum(),
            known_active=len(s),unknown_active=(sub.active & ~sub.known).sum(),dollars=s.realized.sum(),
            mean=s.realized.mean(),gross_win=s.realized.clip(lower=0).sum(),gross_loss=-s.realized.clip(upper=0).sum(),
            dd=(np.maximum.accumulate(series)-series).max(),matched=observed.null.sum(),
            advantage=(observed.realized-observed.null).sum()))
    return records


def main():
    z=load()
    g=learn(z)
    g.to_parquet(HERE/"weekly.parquet",index=False)
    records=[]
    policies={"breakout":np.ones(len(g)),"fade":-np.ones(len(g)),
              "break_high_reversal":g.high_break.astype(int),"fade_high_reversal":-g.high_break.astype(int),
              "break_small_spread":g.contact_spread.le(.25*g.scale).astype(int)}
    for variant in ["state","state_break"]:
        edge=g[variant+"_edge"]
        cost=g[variant+"_cost"].clip(lower=0)
        policies[variant+"_forced"]=np.where(edge.ge(0),1,-1)
        policies[variant+"_money"]=np.where(edge.abs().gt(cost),np.sign(edge),0)
    for name,a in policies.items():
        for queue in ["fixed","open"]:
            records+=summarize(g,np.asarray(a),name,queue)
    pd.DataFrame(records).to_csv(HERE/"performance.csv",index=False)
    print("complete",len(g),"held-forward physical decisions",flush=True)


if __name__=="__main__":main()
