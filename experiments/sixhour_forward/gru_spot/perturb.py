"""Causal single-column interventions on the already trained GRU and native spot actor."""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit

from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .day_feature import OUT
from .market import DEST
from .threshold_audit import med_bounds


@njit
def offered(emb,pos,eq,mid,eligible,phase,w1,b1,w2,b2,initial,min_eq,lev):
    actions=np.zeros(len(emb),np.int8)
    q=np.empty((len(emb),3))
    for i in range(len(emb)):
        x=np.zeros(68)
        x[:64]=emb[i];x[64+pos[i]+1]=1.;x[67]=np.log(max(.01,min(100.,eq[i]/initial)))
        score=w2@np.maximum(w1@x+b1,0.)+b2
        wanted=pos[i];best=score[wanted+1]
        capacity=mid[i]<=lev*eq[i] and eq[i]>min_eq
        if phase[i]==0 or not capacity:wanted=0;best=score[1]
        for candidate in range(-1,2):
            allowed=candidate==0 or ((eligible[i] or candidate==pos[i]) and phase[i]>0 and capacity)
            if allowed and score[candidate+1]>best+1e-8:wanted=candidate;best=score[candidate+1]
        actions[i]=wanted;q[i]=score
    return actions,q


def run(cost):
    import torch
    directory=OUT/f"seed31_oneway{cost:g}"
    directory.mkdir(exist_ok=True)
    params=json.loads((OUT/"scaling.json").read_text())
    correct=np.load(OUT/"correct_column.npy",mmap_mode="r")
    col=params["column"]
    rows=[];fix=[]
    for data,config,week,g,ids,original,head,model in weekly_context(cost,with_model=True):
        original_actions,original_q=offered(original,g.previous_position.to_numpy(np.int64),g.equity_before.to_numpy(),
            np.asarray(data.close[ids]),data.eligible[ids],data.phase[ids],*head,config.initial_equity,config.minimum_equity,config.max_leverage)
        np.testing.assert_array_equal(original_actions,g.intended_position.to_numpy())
        r=np.asarray(correct[ids]);z=(r-params["corrected_mean"])/params["corrected_std"]
        options={"unchanged":data.X[ids,col],"train_mean_present":np.full(len(ids),params["old_mean"]),
            "missing_mask":np.full(len(ids),np.nan),"true_with_old_scaler":r,
            "true_mapped_to_old":params["old_mean"]+z*params["old_std"],
            "true_mapped_reversed":params["old_mean"]-z*params["old_std"],
            "negative_current_price_over_atr":-data.close[ids]/data.atr[ids]}
        for mode,x in options.items():
            features=np.asarray(data.X[ids]).copy()
            features[:,col]=x
            with torch.no_grad():e=model.encode(torch.from_numpy(features)).cpu().numpy()
            if mode=="unchanged":np.testing.assert_allclose(e,original,rtol=0,atol=1e-6)
            act,q=offered(e,g.previous_position.to_numpy(np.int64),g.equity_before.to_numpy(),np.asarray(data.close[ids]),
                data.eligible[ids],data.phase[ids],*head,config.initial_equity,config.minimum_equity,config.max_leverage)
            deviation=q-original_q
            fix.append(dict(week=week,mode=mode,decisions=len(g),choices_changed=(act!=original_actions).sum(),
                max_action_error=np.abs(deviation).max(),mean_abs_score_error=np.abs(deviation).mean(),
                max_embedding_norm=np.linalg.norm(e-original,axis=1).max()))
            for day,p in g.groupby("day"):
                ix=ids[p.index];book=p[BOOK_FIELDS].to_numpy(float);begin=float(p.equity_before.iloc[0])
                for name,k in (("unmodified",-1.),("fixed_0225",.225)):
                    cash,tr,ent,miss,held,_,acts=run_native(e[p.index],book,data.eligible[ix],data.phase[ix],
                        data.fill_contiguous[ix],*head,begin,config.initial_equity,config.minimum_equity,config.max_leverage,.25,k)
                    rows.append(dict(mode=mode,rule=name,day=day,week=week,pnl=cash,turnover=tr,entries=ent,missing=miss,held=held))
    daily=pd.DataFrame(rows)
    daily.to_csv(directory/"daily.csv",index=False)
    pd.DataFrame(fix).to_csv(directory/"fixed_state.csv",index=False)
    maskdays=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    known16=set(maskdays.loc[maskdays["spot_rt_0"].notna(),"day"])
    output=[]
    parent=pd.read_csv(DEST/"hysteresis"/f"seed31_oneway{cost:g}"/"actor_daily.csv").query("anchor=='source_open_equity' and rt==.25")
    for rule,block in daily.groupby("rule"):
        baseline=block[block["mode"].eq("unchanged")].set_index("day").sort_index()
        ref=parent[parent.rule.eq(rule)].set_index("day").loc[baseline.index]
        np.testing.assert_allclose(baseline.pnl,ref.spot,atol=1e-7,rtol=0,equal_nan=True)
        for mode,g in block.groupby("mode"):
            for scope,p in (("all20",g),("same16",g[g.day.isin(known16)])):
                q=p.set_index("day").sort_index();paired=baseline.reindex(q.index)
                jointly=q.pnl.notna()&paired.pnl.notna();delta=q.pnl[jointly]-paired.pnl[jointly]
                w=q.groupby("week").pnl.agg(["size","count","sum"]);complete=w.loc[w["size"].eq(5)&w["count"].eq(5),"sum"]
                lo,hi=med_bounds(complete,4)
                output.append(dict(mode=mode,rule=rule,scope=scope,available=len(q),known=q.pnl.count(),joint_known=jointly.sum(),
                    sum_known=q.pnl.sum(),full=q.pnl.sum(min_count=len(q)),joint_delta=delta.sum(),turnover=q.loc[q.pnl.notna(),"turnover"].sum(),
                    calendar_median_low=lo,calendar_median_high=hi))
    pd.DataFrame(output).to_csv(directory/"scores.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("cost",type=float)
    run(parser.parse_args().cost)
