"""Trajectory shuffles at inference and schedule-matched null admission probabilities."""
import numpy as np
import pandas as pd
import torch

from .dataset import OUT,RES
from .evaluate import select_account,weekly_view,signals_quality
from .train import predict
from .transfer import bundle_model


def order_control(f,streams):
    idx=np.flatnonzero(~f.split.eq("train"))
    q=pd.read_parquet(OUT/"gru_predictions.parquet").query("strategy=='frozen'")
    nominal=q.set_index("id").reindex(f.id.iloc[idx])
    tr=f.loc[f.split.eq("train")]
    rows=[]
    for draw in range(12):
        g=dict(streams)
        rng=np.random.default_rng(52001+draw)
        for lane,count in [("renko","nr"),("clock","nc")]:
            arr=g[lane].copy()
            for i in idx:
                n=int(f[count].iat[i])
                if n>1:
                    arr[i,-n:]=arr[i,-n:][rng.permutation(n)]
            g[lane]=arr
        models,data=bundle_model(OUT/"gru.pt",f,g)
        score=np.mean([predict(m,data,idx) for m in models],axis=0)
        poisoned=f.iloc[idx].copy().reset_index(drop=True)
        poisoned["returned"]=score[:,0];poisoned["profit4"]=score[:,1];poisoned["loss8"]=score[:,2]
        for split,population in poisoned.groupby("split"):
            for scope,visits in [("first",population[population.n.eq(1)]),("all",population)]:
                for record in signals_quality(visits,tr if scope=="all" else tr[tr.n.eq(1)]):
                    col=record["target"]
                    typical=float(np.abs(visits[col].to_numpy()-nominal.loc[visits.id,col].to_numpy()).mean())
                    rows.append(dict(draw=draw,split=split,scope=scope,forecast_delta_mae=typical,**record))
    pd.DataFrame(rows).to_csv(OUT/"order_shuffle.csv",index=False)


def fast_week(data,mask,days):
    xv=data.signal.to_numpy();ex=data.end4.to_numpy();p=data.pnl4.to_numpy()
    d=days.get_indexer(data.day)
    pnl=np.zeros(len(days));count=np.zeros(len(days),int)
    free=-1;prev=-1
    for j in np.flatnonzero(mask):
        if d[j]!=prev: free=-1;prev=d[j]
        if xv[j]<free: continue
        count[d[j]]+=1
        pnl[d[j]]+=p[j]
        free=int(ex[j]) if np.isfinite(p[j]) else np.iinfo("int64").max
    day=pd.DataFrame({"cash":pnl,"orders":count},index=days)
    week=weekly_view(day)
    ix=week.full_calendar
    return week.cash[ix],day


def aligned_null(frame,calendar):
    records=[]
    for split,g in frame.groupby("split"):
        days=pd.Index(sorted(calendar[calendar.split==split].day),name="day")
        for scope in ["first","all"]:
            v=(g[g.n.eq(1)] if scope=="first" else g).sort_values(["day","signal","id"]).reset_index(drop=True)
            v["distance_bin"]=np.digitize(v.remain,[2.,4.,8.])
            for cut in [25,75]:
                real=v.returned.ge(v[f"{scope}_returned_q{cut}"]).to_numpy()
                actual,observed=fast_week(v,real,days)
                _,slow=select_account(v[real],days)
                np.testing.assert_allclose(slow.cash,observed.cash,equal_nan=True)
                for kind,cols in [("day",["day"]),("day_direction_distance",["day","side","distance_bin"])]:
                    cells=[(ix,int(real[ix].sum())) for ix in v.groupby(cols).indices.values()]
                    vals=[]
                    for draw in range(250):
                        rng=np.random.default_rng(81000+draw)
                        allow=np.zeros(len(v),bool)
                        for group,n in cells:
                            if n: allow[rng.choice(group,n,replace=False)]=True
                        trial,dy=fast_week(v,allow,days)
                        pair=pd.concat([actual,trial],axis=1).dropna()
                        diff=pair.iloc[:,0]-pair.iloc[:,1]
                        vals.append((trial.median(),dy.cash.sum(),diff.median(),diff.mean(),dy.orders.sum()))
                    summaries=np.asarray(vals)
                    row=dict(split=split,scope=scope,cut=cut,matching=kind,model_median_week=actual.median(),
                             model_settled_cash=observed.cash.sum(),model_orders=observed.orders.sum(),draws=len(vals),
                             n_changeable=sum(len(group) for group,n in cells if 0<n<len(group)))
                    for j,name in enumerate(["null_median_week","null_known_cash","paired_median_week_diff","paired_mean_week_diff","orders"]):
                        row.update({name+"_q"+str(q):v for q,v in zip([5,50,95],np.percentile(summaries[:,j],[5,50,95]))})
                    records.append(row)
    pd.DataFrame(records).to_csv(OUT/"matched_controls.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    raw=pd.read_parquet(OUT/"rows.parquet")
    obj=np.load(OUT/"streams.npz")
    streams={name:obj[name] for name in obj.files}
    order_control(raw,streams)
    scored=pd.read_parquet(OUT/"gru_predictions.parquet").query("strategy=='frozen'")
    frame=raw.merge(scored,on=["id","day","signal","n","split"],validate="one_to_one")
    aligned_null(frame,pd.read_csv(RES/"session_poi_profile/sessions.csv"))
