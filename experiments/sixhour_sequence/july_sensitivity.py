"""Post-seal sensitivity of a single holiday's features to recovered original trade prints."""
import json

import numpy as np
import pandas as pd
import torch
from .dataset import DayView,OUT,RES,TapeFeatures,NS
from .evaluate import select_account
from .feedback_dataset import augment_centers
from .train import SCORES,predict
from .transfer import bundle_model,SEALED
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.poi_route_risk.prepare import trade_windows


def apply_recovered(view, day):
    prints=pd.read_parquet(RES/"sixhour_forward/inputs/prints"/(day+".parquet"))
    sw=trade_windows(prints.ts_recv.to_numpy(),prints.price.to_numpy(),prints["size"].to_numpy(),
                     view.s.t.to_numpy(),pd.Timestamp(day+" 08:00",tz="Europe/London").value)
    for col,values in sw.items():view.s[col]=values
    view.flow=TapeFeatures(prints.ts_recv.to_numpy(),prints["size"].to_numpy(),prints.side.to_numpy())


def run():
    day="2026-07-03";torch.set_num_threads(2)
    f=augment_centers(pd.read_parquet(OUT/"paths.parquet"))
    g=f[f.day.eq(day)].copy().reset_index(drop=True)
    ep=pd.read_parquet(RES/"session_poi_profile/episodes.parquet")
    native=tape(day);raw,t,b,a,seg=native
    view=DayView(day,ep[ep.day.eq(day)],native)
    old=pd.read_parquet(OUT/"gru_predictions.parquet").query("strategy=='frozen'").set_index("id").loc[g.id]
    per=[];scores={}
    for stage in ["original","recovered"]:
        if stage=="recovered":
            apply_recovered(view,day)
        buckets=[[],[],[]]
        for r in g.itertuples():
            j=index_at(raw,t,seg,r.signal)
            snap,lanes=view.encode(r.signal,r.center,r.side,(b[j]+a[j])/20)
            for pack,v in zip(buckets,(snap,lanes[0][0],lanes[1][0])):pack.append(v)
        X=dict(zip(["snap","renko","clock"],map(np.asarray,buckets)))
        models,data=bundle_model(OUT/"gru.pt",g,X)
        scores[stage]=np.mean([predict(m,data,np.arange(len(g))) for m in models],axis=0)
    np.testing.assert_allclose(old.returned,scores["original"][:,0],atol=1e-5)
    cuts=json.loads(SEALED.read_text())["thresholds"]["gru"]
    for scope,keep in [("first",g.n.eq(1).to_numpy()),("all",np.ones(len(g),bool))]:
        for q in [25,75]:
            threshold=cuts[f"{scope}_returned_q{q}"]
            base=keep&(scores["original"][:,0]>=threshold);fresh=keep&(scores["recovered"][:,0]>=threshold)
            a,_=select_account(g[base],[day]);new,_=select_account(g[fresh],[day])
            per.append(dict(scope=scope,q=q,n=keep.sum(),changed_gate=(base!=fresh).sum(),
                            previous_orders=len(a),new_orders=len(new),previous_cash=a.cash.sum(),new_cash=new.cash.sum(),
                            mean_probability_shift=(scores["recovered"][keep,0]-scores["original"][keep,0]).mean(),
                            max_absolute_probability_shift=np.abs(scores["recovered"][keep,0]-scores["original"][keep,0]).max()))
    pd.DataFrame(per).to_csv(OUT/"july_recovered_sensitivity.csv",index=False)
    print(pd.DataFrame(per).round(4).to_string(index=False))


if __name__=="__main__":run()
