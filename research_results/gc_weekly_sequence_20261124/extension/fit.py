"""Learn added cash of holding at the old exit, evaluated on shared and reusable slots."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate
from ledger import fixed_queue

TERMS=[0,30,180,600]
BASE=["scale","confirm","side","reverse","elapsed","x_spread"]
STATE=["spread","mark","mfe","mae","giveback","recovery","late_change","day_vwap_distance",
       "log_volume","log_effort","flow","early_flow","late_flow","late_volume_share"]


def data():
    d=pd.read_parquet(RUN/"data/meta.parquet").merge(pd.read_parquet(HERE/"actions.parquet"),
        on="origin_id",validate="one_to_one",sort=False)
    arr=np.load(RUN/"data/arrays.npz")
    np.testing.assert_array_equal(d.origin_id,arr["origin_id"])
    d["p_aux"]=arr["p_break"]
    d["reverse"]=d.exit_reason.eq("reverse").astype(int)
    d["confirm"]=d.family.str[-1].astype(int)
    d["base"]=d.scale.astype(str)+"/"+d.family
    d["priority"]=3-d.confirm+2*d.scale.eq(2).astype(int)
    for key in ["london","america","london_america"]:
        d["session_"+key]=d.session_bucket.eq(key).astype(int)
    return d


def choose(d):
    folds=json.loads((RUN/"data/folds.json").read_text())
    out=[]
    features=BASE+STATE+["session_london","session_america","session_london_america"]
    with threadpool_limits(1):
        for f in folds:
            tr=d.iloc[:f["train_stop"]]
            ev=d.iloc[f["test_start_idx"]:f["test_stop"]].copy()
            train=tr[tr.end600.ge(0)&tr.end600.lt(ev.signal_ns.min())]
            assert len(train)>1500 and train.end600.max()<ev.signal_ns.min()
            for name,cols in [("old_clock",BASE),("path",features),("path_risk",features+["p_aux"])]:
                gains=np.zeros((len(ev),len(TERMS)))
                for j,sec in enumerate(TERMS[1:],1):
                    gain=(train[f"net{sec}"]-train.net0).clip(-12,12)
                    model=HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=7,
                        min_samples_leaf=80,l2_regularization=8,learning_rate=.07,
                        early_stopping=False,random_state=2026)
                    model.fit(train[cols],gain)
                    gains[:,j]=model.predict(ev[cols])
                ev[name]=gains.argmax(axis=1)
                # Require an extra 50 cents of predicted value to keep a position at risk.
                if name=="path_risk":
                    hurdle=np.where((ev.mark<=-2)|(ev.giveback>=2),.5,.15)
                    ev["path_risk_guard"]=np.where(gains.max(axis=1)>hurdle,gains.argmax(axis=1),0)
            for j,sec in enumerate(TERMS):
                ev["fixed_"+str(sec)]=j
            ev["hold_if_green"]=np.where(ev.mark>0,2,0)
            ev["oracle"]=np.argmax(np.nan_to_num(ev[[f"net{s}" for s in TERMS]].to_numpy(),nan=-1e20),axis=1)
            out.append(ev)
    return pd.concat(out,ignore_index=True).sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)


def economics(q):
    names=["fixed_"+str(s) for s in TERMS]+["hold_if_green","old_clock","path","path_risk","path_risk_guard","oracle"]
    cash=q[[f"net{x}" for x in TERMS]].to_numpy()
    ends=q[[f"end{x}" for x in TERMS]].to_numpy()
    safe=np.where(q.decision>=0,q.decision+600*10**9+10**8,q.signal_ns+1502*10**9)
    paired=fixed_queue(q.assign(exit_ns=safe))
    result=[]
    for name in names:
        idx=q[name].to_numpy()
        ii=np.arange(len(q))
        chosen=cash[ii,idx]
        end=ends[ii,idx]
        # When the original decision cannot be observed there is no extension
        # authorization. Apply the historical 901-second unknown-position reserve.
        chosen_end=np.where(end>=0,end,np.where(q.decision>=0,q.decision+
            np.take(TERMS,idx)*10**9+10**8,q.signal_ns+901*10**9))
        active=fixed_queue(q.assign(exit_ns=chosen_end))
        if name=="fixed_0":
            ref=pd.read_parquet(RUN/"evaluation/ledger.parquet",columns=["origin_id","common"])
            np.testing.assert_array_equal(np.sort(q.loc[active,"origin_id"]),np.sort(ref.loc[ref.common,"origin_id"]))
        for queue,mask in [("fixed",paired),("open",active)]:
            z=q.loc[mask,["origin_id","date","fold_id","side","base","session_bucket","net0","mark","reverse"]].copy()
            z["action"]=idx[mask];z["money"]=chosen[mask]
            z["gain"]=z.money-z.net0
            physical=z[z.money.notna()]
            all_known=np.isfinite(cash[mask]).all(axis=1)
            hold=z.loc[all_known].copy()
            null=np.zeros(len(hold))
            c=cash[mask][all_known]
            for j in range(len(TERMS)):
                hold["take"]=hold.action.eq(j)
                null+=hold.groupby(["date","side","base","session_bucket"])["take"].transform("mean").to_numpy()*c[:,j]
            hold["random"]=null
            for period,sub in [("overall",hold),*hold.groupby("fold_id")]:
                weeks=sub.groupby("fold_id")[["money","gain","random"]].sum()
                lo,hi=evaluate.ci(weeks.gain)
                lo_r,hi_r=evaluate.ci(weeks.money-weeks.random)
                result.append(dict(rule=name,queue=queue,period=period,paired=len(sub),known_active=len(physical) if period=="overall" else np.nan,
                    slots=len(z) if period=="overall" else np.nan,observed_cash=physical.money.sum() if period=="overall" else np.nan,
                    net=sub.money.sum(),baseline=sub.net0.sum(),gain=sub.gain.sum(),spread_matched_gain=(sub.money-sub.random).sum(),
                    gain_lo=lo,gain_hi=hi,random_lo=lo_r,random_hi=hi_r,extended=sub.action.gt(0).sum(),
                    gain_losers=sub.loc[sub.net0<0,"gain"].sum(),gain_winners=sub.loc[sub.net0>0,"gain"].sum(),
                    max_dd=evaluate.max_dd(sub.money),minus_best=weeks.money.sum()-weeks.money.max(),
                    winning_weeks=weeks.money.gt(0).sum()))
    pd.DataFrame(result).to_csv(HERE/"performance.csv",index=False)


if __name__=="__main__":
    d=choose(data())
    d.to_parquet(HERE/"decisions.parquet",index=False)
    economics(d)
