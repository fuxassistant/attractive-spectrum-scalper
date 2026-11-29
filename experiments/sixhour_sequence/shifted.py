"""Additional shifted-target test with the same frozen real-market context."""
import json

import numpy as np
import pandas as pd
import torch

from .dataset import DayView,OUT
from .evaluate import signals_quality,summarize
from .train import SCORES,predict
from .transfer import FWD,SEALED,bundle_model


def run():
    torch.set_num_threads(2)
    receipt=json.loads(SEALED.read_text())
    visits=pd.read_parquet(FWD/"inputs/contact_stream.parquet").query("bank=='clock'")
    cf=pd.read_parquet(FWD/"inputs/decisions.parquet")
    cf=cf.sort_values(["day","signal","id"]).reset_index(drop=True)
    cf=cf.rename(columns={"seconds":"elapsed","deadline_ns":"deadline"})
    cf["n"]=1;cf["split"]="forward"
    for col in ["pnl4","pnl_inf","ret"]:cf[col]=np.nan
    block=[[],[],[]];length=[]
    for day,g in cf.groupby("day"):
        view=DayView(day,visits[visits.day.eq(day)])
        for r in g.itertuples():
            snap,lane=view.encode(r.signal,r.center,r.side,r.mid)
            for pack,v in zip(block,[snap,lane[0][0],lane[1][0]]):pack.append(v)
            length.append((lane[0][1],lane[1][1]))
    cf[["nr","nc"]]=np.asarray(length)
    x=dict(zip(["snap","renko","clock"],map(np.asarray,block)))
    scores=[]
    for mode in ["geometry","gru"]:
        ensemble,data=bundle_model(OUT/(mode+".pt"),cf,x)
        s=np.mean([predict(m,data,np.arange(len(cf))) for m in ensemble],axis=0)
        g=cf[["id","bank","day","signal","remain","minutes"]].join(pd.DataFrame(s,columns=SCORES))
        baseline=pd.read_parquet(OUT/(mode+"_forward_predictions.parquet")).set_index("id")
        real=g[g.bank.eq("clock")].set_index("id")
        np.testing.assert_allclose(real.returned,baseline.loc[real.index,"returned"],atol=1e-5)
        g["mode"]=mode;scores.append(g)
    scores=pd.concat(scores,ignore_index=True)
    lab=pd.read_parquet(FWD/"outcomes/labels.parquet",columns=["id","returns"]).rename(columns={"returns":"ret"})
    scores=scores.merge(lab,on="id",validate="many_to_one")
    orders=pd.read_parquet(FWD/"outcomes/orders.parquet").query("gap==0")
    for cap,key in [(4.,"4"),(np.inf,"_inf")]:
        a=orders.loc[orders.cap.eq(cap),["id","end","pnl"]].rename(columns={"end":"end"+key,"pnl":"pnl"+key})
        scores=scores.merge(a,on="id",validate="many_to_one")
    train=pd.read_parquet(OUT/"rows.parquet").query("split=='train' and n==1")
    days=pd.read_parquet(FWD/"inputs/origin_slots.parquet",columns=["day"]).day.unique()
    rows=[];qual=[]
    for (bank,mode),g in scores.groupby(["bank","mode"]):
        qual.extend(dict(bank=bank,mode=mode,**r) for r in signals_quality(g,train))
        for key,cut in [("all",np.ones(len(g),bool)),("q25",g.returned.ge(receipt["thresholds"][mode]["first_returned_q25"])),
                        ("q75",g.returned.ge(receipt["thresholds"][mode]["first_returned_q75"]))]:
            for arm in ["4","_inf"]:
                stat,_,_=summarize(g[cut],days,arm)
                rows.append(dict(bank=bank,mode=mode,gate=key,arm=arm,**stat))
    pd.DataFrame(qual).to_csv(OUT/"shifted_quality.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"shifted_accounts.csv",index=False)
    scores.to_parquet(OUT/"shifted_scored.parquet",index=False)


if __name__=="__main__":run()
