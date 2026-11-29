"""Model the order of return and risk barriers, then price identical actions by class."""
import argparse
import hashlib
import os
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .dataset import OUT,RES,DayView
from .evaluate import summarize
from .paths_dataset import CAPS
from .train import Model,SEEDS,mature_window,prepare
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at


def streams(f):
    hist=np.load(OUT/"streams.npz")
    extra=f[f.split.eq("forward")]
    digest=hashlib.sha256("\n".join(extra.id).encode()).hexdigest()
    saved=OUT/"path_forward_streams.npz"
    if saved.is_file():
        with np.load(saved) as packed:
            if str(packed["ids"])!=digest: raise ValueError("Forward stream row IDs changed")
            return {key:np.concatenate((hist[key],packed[key])) for key in ["snap","renko","clock"]}
    visits=pd.read_parquet(RES/"sixhour_forward/inputs/contact_stream.parquet").query("bank=='clock'")
    seq=[[],[],[]]
    for day,g in extra.groupby("day",sort=False):
        native=tape(day);raw,t,b,a,seg=native
        view=DayView(day,visits[visits.day.eq(day)],native)
        for r in g.itertuples():
            k=index_at(raw,t,seg,r.signal)
            mid=(b[k]+a[k])/20
            center=round(2*(mid+r.side*(r.remain+.5)))/2
            snap,lanes=view.encode(r.signal,center,r.side,mid)
            assert (r.nr,r.nc)==(lanes[0][1],lanes[1][1])
            for out,values in zip(seq,[snap,lanes[0][0],lanes[1][0]]): out.append(values)
    new=dict(zip(["snap","renko","clock"],map(np.asarray,seq)))
    with NamedTemporaryFile(dir=OUT,suffix=".npz",delete=False) as tmp:
        np.savez_compressed(tmp,ids=digest,**new)
    os.replace(tmp.name,saved)
    return {key:np.concatenate((hist[key],more),axis=0) for key,more in new.items()}


def fit(data,classes,idx,mode,seed,weight):
    torch.manual_seed(seed)
    model=Model(data,mode)
    model.head[-1]=nn.Linear(24,8)
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.025)
    rng=np.random.default_rng(seed)
    train=idx[classes[idx]>=0]
    y=torch.from_numpy(classes.astype("int64"))
    weights=torch.from_numpy(np.asarray(weight,dtype=np.float32))
    for _ in range(16):
        shuffled=rng.permutation(train)
        for j in range(0,len(shuffled),256):
            sel=shuffled[j:j+256]
            opt.zero_grad(set_to_none=True)
            raw=nn.functional.cross_entropy(model(*data.batch(sel)),y[sel],reduction="none")
            err=(raw*weights[sel]).sum()/weights[sel].sum()
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict_all(model,data,n):
    return np.concatenate([torch.softmax(model(*data.batch(np.arange(start,min(start+512,n)))),dim=1).numpy()
                           for start in range(0,n,512)])


def structural_payout(f):
    # Each class predicts its cash alternatives; the realized class is never an input.
    n=len(f);arr=np.zeros((n,8,3))
    lip=f.remain.to_numpy()-f.spread.to_numpy()
    for k in range(8):
        for j,cap in enumerate(CAPS):
            if j<k%4: arr[:,k,j]=-float(cap)
            elif k<4: arr[:,k,j]=lip
    return arr


def estimate(f,base,probs,history,test,adaptive):
    kinds=f.path_class.to_numpy()
    ok=history[kinds[history]>=0]
    cash=f[[f"pnl{cap}" for cap in CAPS]].to_numpy()
    first=f.n.eq(1).to_numpy()
    residual=cash[ok]-base[ok,kinds[ok]]
    current=base[test].copy()
    pred=probs[test].copy()
    for scope in [False,True]:
        take=first[ok]==scope
        use=first[test]==scope
        if not use.any():continue
        if adaptive:
            # Small shift relative to model prediction, estimated on strictly previous dates.
            counts=np.bincount(kinds[ok][take],minlength=8)
            prior=probs[ok[take]].sum(0)
            ratio=(counts+20)/(prior+20)
            pred[use]*=ratio
            pred[use]/=pred[use].sum(1)[:,None]
        for k in range(8):
            cls=kinds[ok]==k
            centered=residual[cls]
            if not len(centered): continue
            aggregate=np.mean(centered,axis=0)
            local=residual[cls&take]
            # Whole-class cash mean supplies 20 pseudo-observations for rare first-visits.
            correction=(np.sum(local,axis=0)+20*aggregate)/(len(local)+20)
            current[use,k,:]+=correction
    return pred,np.sum(pred[:,:,None]*current,axis=1)


def learning_weights(f,idx,balanced):
    w=np.ones(len(f))
    if balanced:
        visible=f.iloc[idx].copy()
        visible=visible[visible.path_class>=0]
        visible["first"]=visible.n.eq(1)
        count=visible.groupby(["day","first"]).id.transform("size")
        strata=visible.groupby("day")["first"].transform("nunique")
        adjusted=1/(count*strata)
        w[visible.index]=adjusted/adjusted.mean()
    return w


def score(mode,tag,balanced):
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"paths.parquet")
    tr=np.flatnonzero(f.split.eq("train"))
    data,norm=prepare(f,streams(f),tr)
    proba=[];states=[]
    weight=learning_weights(f,tr,balanced)
    for seed in SEEDS:
        m=fit(data,f.path_class.to_numpy(),tr,mode,seed,weight)
        proba.append(predict_all(m,data,len(f)))
        states.append(m.state_dict())
    torch.save(dict(mode=mode,seeds=SEEDS,states=states,classes=8,caps=CAPS,
                    normalizers=[(n.center.tolist(),n.scale.tolist()) for n in norm],
                    training_end=f.loc[tr,"day"].max(),balanced_days_and_visits=balanced),OUT/(tag+"_path.pt"))
    raw=np.mean(proba,axis=0)
    payout=structural_payout(f)
    reports=[]
    for adapt in ["frozen","weekly","daily"]:
        groups={"frozen":pd.Series("all",index=f.index),"weekly":pd.to_datetime(f.day).dt.to_period("W-SUN"),"daily":f.day}[adapt]
        for _,g in f[~f.split.eq("train")].groupby(groups):
            ix=g.index.to_numpy();earliest=g.signal.min();start=g.day.min()
            hist=tr if adapt=="frozen" else mature_window(f,earliest,start)
            assert (f.day.iloc[hist]<start).all() and (f.deadline.iloc[hist]+100_000_000<earliest).all()
            distribution,values=estimate(f,payout,raw,hist,ix,adapt!="frozen")
            s=g[["id","n","day","signal","split"]].reset_index(drop=True)
            for k in range(8): s[f"p{k}"]=distribution[:,k]
            for j,cap in enumerate(CAPS): s[f"q{cap}"]=values[:,j]
            s["mode"]=tag;s["strategy"]=adapt;s["asof"]=f.day.iloc[hist].max()
            reports.append(s)
        print(mode,adapt,flush=True)
    pd.concat(reports,ignore_index=True).to_parquet(OUT/(tag+"_path_predictions.parquet"),index=False)


def evaluate(mode):
    raw=pd.read_parquet(OUT/"paths.parquet")
    preds=pd.read_parquet(OUT/(mode+"_path_predictions.parquet"))
    f=preds.merge(raw,on=["id","n","day","signal","split"],validate="many_to_one")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv",usecols=["day","split"])
    fwd=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    calendar=pd.concat((cal,fwd),ignore_index=True);results=[];details=[];qual=[]
    caparr=np.asarray(CAPS)
    for (strategy,split),b in f.groupby(["strategy","split"]):
        dates=calendar.loc[calendar.split.eq(split),"day"]
        for scope,g in [("first",b[b.n.eq(1)]),("all",b)]:
            dec=g.path_class.to_numpy()
            qs=g[["q2","q4","q8"]].to_numpy()
            idx=qs.argmax(1)
            clean=g[["p0","p1"]].sum(1).to_numpy()
            revis=g[["p0","p1","p2","p3"]].sum(1).to_numpy()
            known=dec>=0
            row=dict(mode=mode,strategy=strategy,split=split,scope=scope,n=known.sum())
            for name,truth,p in [("physical",dec<4,revis),("clean4",dec<2,clean),("deep",np.isin(dec,[2,3]),revis-clean)]:
                y=truth[known];p=p[known]
                row[name+"_rate"]=y.mean();row[name+"_auc"]=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan
                row[name+"_brier"]=np.mean((p-y)**2)
            qual.append(row)
            rules={"wait":(-np.ones(len(g),int)),
                   "flex_2_4_8":np.where(qs.max(1)>0,caparr[idx],-1),
                   "flex_2_4":np.where(qs[:,:2].max(1)>0,caparr[qs[:,:2].argmax(1)],-1)}
            for j,cap in enumerate(CAPS):
                rules[f"always_{cap}"]=np.full(len(g),cap)
                rules[f"positive_{cap}"]=np.where(qs[:,j]>0,cap,-1)
            for rule,sel in rules.items():
                v=g.copy()
                v["cap_selected"]=sel
                v["pnlX"]=np.nan;v["endX"]=-1
                for cap in CAPS:
                    choice=v.cap_selected.eq(cap)
                    v.loc[choice,"pnlX"]=v.loc[choice,"pnl"+str(cap)]
                    v.loc[choice,"endX"]=v.loc[choice,"end"+str(cap)]
                v=v[sel>0]
                stat,d,w=summarize(v,dates,"X")
                keys=dict(mode=mode,strategy=strategy,split=split,scope=scope,rule=rule)
                results.append(dict(**keys,**stat,proposed2=(sel==2).sum(),proposed4=(sel==4).sum(),proposed8=(sel==8).sum()))
                details.append(w.rename_axis("week").reset_index().assign(**keys))
    pd.DataFrame(results).to_csv(OUT/(mode+"_path_accounts.csv"),index=False)
    pd.concat(details,ignore_index=True).to_csv(OUT/(mode+"_path_weekly.csv"),index=False)
    pd.DataFrame(qual).to_csv(OUT/(mode+"_path_quality.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["geometry","gru"])
    p.add_argument("--balanced",action="store_true")
    args=p.parse_args();tag=("balanced_" if args.balanced else "")+args.mode
    score(args.mode,tag,args.balanced);evaluate(tag)
