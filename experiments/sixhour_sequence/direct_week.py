"""Learn a flat-decision policy through the exact expected one-position historical account."""
import argparse
import copy
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .analogs import frozen_hidden
from .dataset import OUT,RES
from .train import Normalizer,SEEDS,geometry


def source():
    f=pd.read_parquet(OUT/"mirror_paths.parquet")
    old=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    cal=pd.concat([old,extra],ignore_index=True).sort_values("day").reset_index(drop=True)
    assert set(f.day)==set(cal.day)
    return f,cal


def matrix(f,tr,representation):
    raw=geometry(f) if representation=="geometry" else frozen_hidden(f)
    norm=Normalizer(raw,tr);scaled=norm.transform(raw)
    transform=PCA(n_components=8,whiten=True,svd_solver="full").fit(scaled[tr])
    pca=np.clip(transform.transform(scaled),-5,5)
    direct=np.column_stack((np.log1p(f.minutes),f.remain,f.spread,np.log1p(f.elapsed),f.side)).astype("float32")
    direct_norm=Normalizer(direct,tr)
    x=np.column_stack((pca,direct_norm.transform(direct))).astype("float32")
    payload=dict(center=norm.center.tolist(),scale=norm.scale.tolist(),pca_mean=transform.mean_.tolist(),
                 components=transform.components_.tolist(),variance=transform.explained_variance_.tolist(),
                 direct_center=direct_norm.center.tolist(),direct_scale=direct_norm.scale.tolist())
    return torch.from_numpy(x),payload


class Market:
    def __init__(self,f,cal):
        self.cal=cal.copy()
        self.cal["week"]=pd.to_datetime(cal.day).dt.to_period("W-SUN")
        self.days=pd.Index(cal.day)
        width=f.groupby("day").size().max()
        size=(len(cal),width)
        rows=np.zeros(size,np.int64);active=np.zeros(size,bool)
        cash=np.zeros((*size,2),np.float32)
        future=np.tile(np.arange(1,width+1)[None,:,None],(len(cal),1,2))
        known=np.ones(len(cal),bool)
        for day,g in f.sort_values(["day","signal","id"],kind="stable").groupby("day"):
            d=self.days.get_loc(day);n=len(g)
            rows[d,:n]=g.index;active[d,:n]=True
            y=g[["pnl4","away_pnl4"]].to_numpy()
            known[d]=np.isfinite(y).all()
            cash[d,:n]=np.nan_to_num(y,nan=0.) # Used only on explicitly complete days for reported expectations.
            times=g.signal.to_numpy()
            for j,col in enumerate(["end4","away_end4"]):
                end=g[col].to_numpy()
                slot=np.where(end>=0,times.searchsorted(end,"left"),n)
                future[d,:n,j]=np.maximum(slot,np.arange(1,n+1))
        self.rows=torch.from_numpy(rows);self.active=torch.from_numpy(active)
        self.cash=torch.from_numpy(cash);self.next=torch.from_numpy(future)
        self.cal["fully_known"]=known
        by=self.cal.groupby("week")
        self.complete=by.size().eq(5)&by.fully_known.all()

    def batch(self,weeks):
        ix=np.flatnonzero(self.cal.week.isin(weeks))
        assert len(ix)==5*len(weeks) and self.cal.fully_known.iloc[ix].all()
        groups=pd.factorize(self.cal.week.iloc[ix],sort=True)[0]
        return self.rows[ix],self.active[ix],self.cash[ix],self.next[ix],torch.from_numpy(groups)


def expected_account(probs,active,cash,release):
    """Backward recursion for expected native cash and order count, batched across days."""
    d,width=probs.shape[:2]
    zero=torch.zeros((d,2),dtype=probs.dtype,device=probs.device)
    future=[zero]*(width+1)
    for k in range(width-1,-1,-1):
        right=torch.stack(future[k+1:],dim=1)
        indices=(release[:,k]-(k+1))[:,:,None].expand(-1,-1,2)
        continuation=torch.gather(right,1,indices)
        immediate=torch.stack((cash[:,k],torch.ones_like(cash[:,k])),dim=-1)
        traded=(probs[:,k,1:,None]*(immediate+continuation)).sum(1)
        value=probs[:,k,0,None]*future[k+1]+traded
        future[k]=torch.where(active[:,k,None],value,future[k+1])
    return future[0]


def fit(model,x,batch,objective,active_floor,epochs,rate):
    rows,active,cash,release,week=batch
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.05)
    dual=0.
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        probs=torch.softmax(model(x[rows]),dim=-1)
        daily=expected_account(probs,active,cash,release)
        amount=torch.zeros(int(week.max())+1).index_add(0,week,daily[:,0])
        if objective=="lower_half":utility=amount.sort().values[:(len(amount)+1)//2].mean()
        else:utility=amount.mean()
        orders=daily[:,1].mean()
        loss=-utility/5+(dual*(2-orders) if active_floor else 0.)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if active_floor:dual=max(0.,dual+.10*float(2-orders.detach()))
    return dict(training_week_utility=float(utility.detach()),training_daily_orders=float(orders.detach()),dual=dual)


@torch.inference_mode()
def inference(model,x,ix):
    return torch.softmax(model(x[ix]),dim=-1).numpy()


def run(representation):
    torch.set_num_threads(1)
    f,cal=source();mkt=Market(f,cal)
    tr=np.flatnonzero(f.split.eq("train"))
    x,features=matrix(f,tr,representation)
    training=set(mkt.cal.loc[mkt.cal.split.eq("train"),"week"])
    weeks=sorted(w for w in training if mkt.complete[w] and mkt.cal[mkt.cal.week.eq(w)].split.eq("train").all())
    batch=mkt.batch(weeks)
    future=f[~f.split.eq("train")]
    weekly=pd.to_datetime(f.day).dt.to_period("W-SUN")
    states={};forecasts=[];folds=[]
    for objective in ["mean_week","lower_half"]:
        for activity in [False,True]:
            label=objective+("_at_least_two" if activity else "_free")
            for seed in SEEDS:
                torch.manual_seed(seed)
                model=nn.Linear(x.shape[1],3)
                with torch.no_grad():
                    nn.init.normal_(model.weight,mean=0.,std=.03)
                    model.bias.copy_(torch.tensor([np.log(2),0.,0.],dtype=torch.float32))
                init_stats=fit(model,x,batch,objective,activity,96,.015)
                states[label+"_"+str(seed)]=copy.deepcopy(model.state_dict())
                for schedule in ["frozen","weekly"]:
                    key=pd.Series("all",index=f.index) if schedule=="frozen" else weekly
                    for target,g in future.groupby(key):
                        current=model;hist=weeks;stats=init_stats;updated=False
                        if schedule=="weekly":
                            chosen=[w for w,ok in mkt.complete.items() if ok and target-16<=w<target][-8:]
                            if len(chosen)==8:
                                hist=chosen;current=copy.deepcopy(model)
                                stats=fit(current,x,mkt.batch(hist),objective,activity,12,.003)
                                updated=True
                        used=mkt.cal[mkt.cal.week.isin(hist)]
                        max_maturity=int((f.loc[f.day.isin(used.day),"deadline"]+100_000_000).max())
                        assert max_maturity<g.signal.min()
                        prob=inference(current,x,g.index.to_numpy())
                        out=g[["id","day","signal","split"]].copy()
                        out["wait"],out["toward"],out["away"]=prob.T
                        out["seed"]=str(seed);out["goal"]=label;out["schedule"]=schedule
                        forecasts.append(out)
                        folds.append(dict(representation=representation,seed=seed,goal=label,schedule=schedule,
                            group=str(target),history_weeks=len(hist),updated=updated,history_last=used.day.max(),
                            weekly_expected_cash_target=objective,first_signal=int(g.signal.min()),last_maturity=max_maturity,**stats))
            print(representation,label,flush=True)
    report=pd.concat(forecasts,ignore_index=True)
    ensemble=report.groupby(["id","day","signal","split","goal","schedule"],as_index=False)[["wait","toward","away"]].mean()
    ensemble["seed"]="ensemble"
    report=pd.concat([report,ensemble],ignore_index=True)
    report.to_parquet(OUT/("direct_"+representation+"_predictions.parquet"),index=False)
    pd.DataFrame(folds).to_csv(OUT/("direct_"+representation+"_folds.csv"),index=False)
    torch.save(dict(representation=representation,states=states,transforms=features),OUT/("direct_"+representation+".pt"))
    (OUT/("direct_"+representation+"_training.json")).write_text(json.dumps(dict(training_weeks=[str(w) for w in weeks],
        training_dates=sorted(mkt.cal[mkt.cal.week.isin(weeks)].day),epochs=96,weekly_epochs=12,action_names=["WAIT","TOWARD","AWAY"],
        seed=list(SEEDS),input_n=x.shape[1]),indent=2),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("representation",choices=["geometry","latent"])
    with threadpool_limits(limits=1):run(cli.parse_args().representation)
