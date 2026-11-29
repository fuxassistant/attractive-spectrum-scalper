"""A second forecast at the public local expansion and an order cancellation sensitivity."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS, quotes
from experiments.poi_selfcrit_90.scores import day_interval
from .data import CONTEXT, Day, OUT, race
from .evaluate import marks
from .execution import GAME, TTL, market_exit, settle_entry
from .learn import Predictor, SEEDS, transform


def expanded():
    meta=pd.read_parquet(OUT/"origins.parquet")
    rows=[]; seq=[]
    for date,grp in meta.groupby("date"):
        day=Day(pd.read_parquet(CACHE/date/"seconds.parquet"))
        london=pd.Timestamp(date+" 08:00",tz="Europe/London").value
        for r in grp.itertuples(index=False):
            i=day.t.searchsorted(r.visit_ns)
            end=min(i+5401,day.ends[day.ends.searchsorted(i,"right")],len(day.t)-1)
            p=day.mid[i+1:end]
            micro,k=race(p,r.low-.25*r.scale,r.high+.25*r.scale,15,300)
            radius=max(5.,2*r.scale)
            macro,j=race(p,r.mid-radius,r.mid+radius,60,5400)
            item=dict(episode_id=r.episode_id,date=date,split=r.split,visit_ns=r.visit_ns,low=r.low,
                      high=r.high,scale=r.scale, radius=radius,micro=micro,macro=macro,
                      local_time=-1,large_time=-1 if j<0 else day.t[i+1+j])
            if k>=0:
                assert j<0 or j>k
                q=i+1+k
                item.update(local_time=day.t[q],elapsed=k+1,displacement=day.mid[q]-r.mid,
                            remaining_up=r.mid+radius-day.mid[q],remaining_down=day.mid[q]-(r.mid-radius),
                            spread=day.spread[q],vol=day.sd[q],signed_move60=day.mid[q]-day.mid[q-60])
                seq.append(day.window(q,(day.t[q]-london)/(3600*NS))[0])
            rows.append(item)
    table=pd.DataFrame(rows)
    table.to_parquet(OUT/"events.parquet",index=False)
    return table,np.stack(seq)


def second_forecast(table, seq):
    history=table[table.local_time>=0].reset_index(drop=True)
    stats=np.load(OUT/"scaling.npz")
    x=torch.from_numpy(transform(seq,(stats["sequence_center"],stats["sequence_scale"])))
    weights=torch.load(OUT/"weights.pt",map_location="cpu",weights_only=True)
    encoded=[]
    torch.set_num_threads(3)
    with torch.no_grad():
        for seed in SEEDS:
            net=Predictor(x.shape[-1],2*len(CONTEXT))
            net.load_state_dict(weights[f"pre_{seed}"])
            encoded.append(np.concatenate([net.encoder(batch)[1][0].numpy() for batch in x.split(256)]))
    feats=history[["scale","radius","micro","elapsed","remaining_up","remaining_down","spread","vol","signed_move60"]].to_numpy()
    tr=history.split.eq("train") & history.macro.ge(0)
    future=~history.split.eq("train")
    test=history[future].copy()
    targets=test.macro.to_numpy()
    priors=history[tr].groupby(["micro","macro"]).size().unstack(fill_value=0)+.5
    probs={"observed_direction": (priors.div(priors.sum(axis=1),axis=0)).loc[test.micro].to_numpy()}
    for arm,features in (("new_geometry",feats),("new_geometry_ssl",np.column_stack([feats,*encoded]))):
        model=HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=7,min_samples_leaf=50,
                                             l2_regularization=2,early_stopping=False,random_state=9147)
        with threadpool_limits(3):
            model.fit(features[tr],history.loc[tr,"macro"])
            probs[arm]=model.predict_proba(features[future])
    f=pd.read_parquet(OUT/"forecast_index.parquet")
    p0=pd.DataFrame(np.load(OUT/"probabilities.npz")["ssl_E1"],index=f.episode_id)
    probs["before_expansion"]=p0.loc[test.episode_id].to_numpy()
    report=[]
    for phase in ("cal","test"):
        keep=test.split.eq(phase).to_numpy() & (targets>=0)
        losses={}
        for name,p in probs.items():
            dist=p[keep]
            losses[name]=-np.log(np.maximum(1.e-8,dist[np.arange(len(dist)),targets[keep]]))
        for name,l in losses.items():
            delta=l-losses["observed_direction"]
            lo,hi=day_interval(delta,test.loc[keep,"date"])
            report.append(dict(split=phase,model=name,n=len(l),logloss=l.mean(),change_vs_direction=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(report).to_csv(OUT/"after_expansion_scores.csv",index=False)


def shortened_leg(proof,stamp,end):
    state="unknown" if proof in ("support_unknown","arrival_unknown") else (
          "empty" if proof in ("expired","post_reject","ineligible") else "fill")
    if stamp>end:
        return "empty",end,"cancelled",0
    return state,stamp,proof,0


def cancel_game(row,t,bid,ask,mode):
    latency=row.latency_ms*1_000_000
    expiry=row.visit_ns+latency+TTL
    cancel=expiry if row.local_time<0 or mode=="original" else min(expiry,row.local_time+latency)
    a=shortened_leg(row.buy_proof,row.buy_stamp,cancel)
    b=shortened_leg(row.sell_proof,row.sell_stamp,cancel)
    state,side,start,second=settle_entry(a,b,latency)
    close_at=max(a[1],b[1])
    if state in ("empty","unknown"):
        return state,close_at,0. if state=="empty" else np.nan
    if state=="both":
        return "both",second,row.high-row.low
    paid,goal=(row.low,row.high) if side==1 else (row.high,row.low)
    left=t.searchsorted(start,"right")-1
    right=t.searchsorted(row.support_end_ns,"right")
    bound=paid-side*max(.30,.5*row.width)
    abort=None
    if mode=="cancel_and_exit" and row.local_time>=0 and (row.micro-1)*side==-1:
        abort=int(row.local_time)
    mark=(bid if side==1 else ask)[left:right]/NS
    reason,end,exit_px=market_exit(t[left:right],mark,start+latency,bound,goal,side,row.visit_ns+GAME,latency,abort)
    return reason,end,(exit_px-paid)*side


def cancellations(events):
    all_paths=pd.read_parquet(OUT/"fills.parquet").query("latency_ms==100")
    f=pd.read_parquet(OUT/"forecast_index.parquet")
    f["p_rotate"]=np.load(OUT/"probabilities.npz")["ssl_E3"][:,1]
    all_paths=all_paths.merge(events[["episode_id","local_time","micro"]],on="episode_id",validate="one_to_one")
    all_paths=all_paths.merge(f[["episode_id","p_rotate"]],on="episode_id",validate="one_to_one")
    threshold=all_paths.loc[all_paths.split.eq("cal")&all_paths.eligible,"p_rotate"].quantile(2/3)
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    records=[]
    for date,grp in all_paths.groupby("date"):
        t,bid,ask,_,_=quotes(sources[date])
        for row in grp.itertuples():
            for arm in ("original","cancel","cancel_and_exit"):
                reason,end,pnl=cancel_game(row,t,bid,ask,arm)
                if arm=="original":
                    np.testing.assert_allclose(pnl,row.pnl,atol=1.e-8,equal_nan=True)
                records.append(dict(arm=arm,split=row.split,eligible=row.eligible,score=row.p_rotate,date=date,
                                    episode_id=row.episode_id,visit_ns=row.visit_ns,reason=reason,exit_ns=end,pnl=pnl))
    d=pd.DataFrame(records).sort_values(["date","visit_ns"])
    d.to_parquet(OUT/"cancel_paths.parquet",index=False)
    result=[]
    for (phase,arm),g in d.groupby(["split","arm"]):
        for policy,mask in (("mechanical",g.eligible),("ssl",g.eligible & (g.score>=threshold))):
            status,cash=marks(g,mask.to_numpy())
            result.append(dict(split=phase,management=arm,gate=policy,submitted=np.isin(status,[1,3]).sum(),
                               empty=((status==1)&g.reason.eq("empty")).sum(),unknown=(status==3).sum(),
                               expansion_exits=((status==1)&g.reason.eq("expansion_exit")).sum(),known_total=np.nansum(cash)))
    pd.DataFrame(result).to_csv(OUT/"cancellation.csv",index=False)


if __name__=="__main__":
    table,x=expanded()
    second_forecast(table,x)
    cancellations(table)
