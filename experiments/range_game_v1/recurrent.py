"""Causal recurrent challenger for range activity and entry, with matched one-state MLP."""
import copy
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .run import OUT,FIT,CAL,CHECK,fit_day,cohorts,json_write
from . import admission,manager,state
from .audit import audit_slot
from sklearn.metrics import roc_auc_score
from experiments.amplitude_player_v1.account import date_interval

class Heads(nn.Module):
    def __init__(self,n,recurrent):
        super().__init__()
        self.proj=nn.Linear(n,16)
        self.recurrent=recurrent
        self.cell=nn.GRU(16,16,batch_first=True) if recurrent else nn.Linear(16,16)
        self.head=nn.Linear(16,2)

    def forward(self,x):
        encoded=torch.tanh(self.proj(x))
        h=self.cell(encoded)[0] if self.recurrent else torch.tanh(self.cell(encoded))
        return self.head(h)


def pack(slots,means=None):
    x=np.stack([s["x"] for s in slots])
    valid=np.stack([s["valid"] for s in slots])
    y=np.stack([np.stack(admission.labels(s),axis=-1) for s in slots])
    if means is None:
        z=x[:,::8][valid[:,::8]]
        means=(z.mean(0),z.std(0).clip(.001),np.nanmean(y[:,:,1]),np.nanstd(y[:,:,1]))
    mu,sd,loc,scale=means
    x=np.clip((x-mu)/sd,-7,7)
    x[~valid]=0.
    # Break recurrent memory at gaps by evaluating/training independent contiguous runs below.
    y[:,:,1]=(y[:,:,1]-loc)/scale
    return x,y,valid,means


def blocks(x,y,valid):
    start=valid & ~np.pad(valid[:,:-1],((0,0),(1,0)))
    end=valid & ~np.pad(valid[:,1:],((0,0),(0,1)))
    si,at=np.nonzero(start)
    ei,en=np.nonzero(end)
    assert np.array_equal(si,ei)
    length=en-at+1
    inputs=np.zeros((len(si),120,x.shape[2]),dtype="float32")
    labels=np.full((len(si),120,2),np.nan,dtype="float32")
    for i,(r,t,n) in enumerate(zip(si,at,length)):
        inputs[i,:n]=x[r,t:t+n]
        labels[i,:n]=y[r,t:t+n]
    return inputs,labels,(si,at,length)


def predictions(net,b,shape,device,means):
    x,_,(si,at,length)=b
    out=np.zeros((*shape,2),dtype="float32")
    with torch.no_grad():
        for a in range(0,len(x),128):
            p=net(torch.as_tensor(x[a:a+128],device=device)).cpu().numpy()
            for j in range(len(p)):
                i=a+j
                out[si[i],at[i]:at[i]+length[i]]=p[j,:length[i]]
    out[:,:,0]=1/(1+np.exp(-np.clip(out[:,:,0],-25,25)))
    out[:,:,1]=out[:,:,1]*means[3]+means[2]
    return out


def loss_fn(p,y):
    known=torch.isfinite(y)
    safey=y.nan_to_num()
    act=F.binary_cross_entropy_with_logits(p[:,:,0],safey[:,:,0],reduction="none")
    val=(p[:,:,1]-safey[:,:,1]).square()
    return sum((z*known[:,:,k]).sum()/known[:,:,k].sum().clamp_min(1) for k,z in enumerate([act,val]))


def train_one(net,b,validation,device):
    rng=np.random.default_rng(301)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    x,y=(torch.as_tensor(a,device=device) for a in b[:2])
    xv,yv=(torch.as_tensor(a,device=device) for a in validation[:2])
    curve=[]
    best=np.inf
    t=perf_counter()
    for epoch in range(1,9):
        net.train()
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/96))):
            loss=loss_fn(net(x[idx]),y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        net.eval()
        with torch.no_grad():
            val=np.mean([loss_fn(net(a),b).item() for a,b in zip(xv.split(128),yv.split(128))])
        curve.append(dict(epoch=epoch,val=float(val),sec=perf_counter()-t))
        if val<best:
            best=val
            keep=copy.deepcopy(net.state_dict())
            chosen=epoch
    net.load_state_dict(keep)
    return curve,chosen


def configure(scores,slots):
    valid,touch=admission._masks(slots)
    floor=np.quantile(scores[:,:,0][valid],.65)
    first,onset=admission._gates(scores[:,:,0],valid,touch,floor)
    entry=scores[:,:,1]
    active=np.quantile(entry[onset>=0],.75)
    threshold=np.inf
    best=0.
    ids=np.array([s["episode_id"] for s in slots])
    target=np.stack([admission.labels(s)[1] for s in slots])
    for v in (0.,.05,.10,.20):
        _,a=admission._choose(first,onset,entry,v)
        ok=a>=0
        cash=target[np.flatnonzero(ok),a[ok]]
        if len(cash)>=30 and len(np.unique(ids[ok]//10080))>=8 and np.isfinite(cash).all() and cash.sum()>best:
            threshold=v
            best=cash.sum()
    return float(floor),float(active),float(threshold)


def run():
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    slots=[s for year in FIT for s in state.load_year(year) if fit_day(s["episode_id"])]
    x,y,v,means=pack(slots)
    del slots
    train=blocks(x,y,v)
    del x,y,v
    cal=[s for year in CAL for s in state.load_year(year)]
    x,y,v,_=pack(cal,means)
    cb=blocks(x,y,v)
    n22=sum(s["episode_id"]<pd.Timestamp("2023-01-01",tz="UTC").value//60_000_000_000 for s in cal)
    val=blocks(x[:n22],y[:n22],v[:n22])
    del x,y,v
    trained={}
    for name,recurrent in [("mlp",False),("gru",True)]:
        torch.manual_seed(301)
        net=Heads(len(state.FEATURES),recurrent).to(device)
        curve,chosen=train_one(net,train,val,device)
        pred=predictions(net,cb,(len(cal),120),device,means)
        floors=configure(pred,cal)
        trained[name]=(net,floors)
        torch.save(net.state_dict(),OUT/f"{name}.pt")
        json_write(OUT/f"{name}_training.json",dict(curve=curve,epoch=chosen,activity=floors[0],
                   active=floors[1],primary=floors[2] if np.isfinite(floors[2]) else None,device=device))
        print(name,chosen,curve[-1]["sec"],flush=True)
    joblib.dump(means,OUT/"nn_scaler.joblib")
    del train,cal,cb,val
    mg=joblib.load(OUT/"manager_full.joblib")
    rows=[]
    diagnostics=[]
    tree=pd.read_parquet(OUT/"slots.parquet").query("role=='all_active_learned_full'").set_index("episode_id")
    for year in CHECK:
        sl=[s for s in state.load_year(year) if s["episode_id"] in tree.index]
        x,y,valid,_=pack(sl,means)
        bs=blocks(x,y,valid)
        touch=np.stack([s["touch"] for s in sl])
        for name,(net,floors) in trained.items():
            p=predictions(net,bs,valid.shape,device,means)
            ac=y[:,:,0]
            ok=np.isfinite(ac)
            diagnostics.append(dict(year=year,name=name,activity_auc=roc_auc_score(ac[ok],p[:,:,0][ok])))
            first,onset=admission._gates(p[:,:,0],valid,touch,floors[0])
            for regime,floor in zip(("active","primary"),floors[1:]):
                act,starts=admission._choose(first,onset,p[:,:,1],floor)
                for s,a,on in zip(sl,starts,act):
                    res=manager.replay(s,a,mg)
                    audit_slot(s,a,res)
                    rows.append(dict(episode_id=s["episode_id"],name=name,regime=regime,net=res["net"],n=res["n"],
                                     unknown=res["unknown"],start=a,activation=on))
    book=pd.DataFrame(rows)
    book["date"]=pd.to_datetime(book.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    book.to_parquet(OUT/"nn_slots.parquet",index=False)
    rows=[]
    for cohort,dates in cohorts(book.date).items():
        for (name,regime),part in book[book.date.isin(dates)].groupby(["name","regime"]):
            a=part.set_index("episode_id")
            other=tree.loc[a.index]
            ok=a.unknown.eq(0)&other.unknown.eq(0)
            delta=(a.net[ok]-other.net[ok]).groupby(a.date[ok]).sum()
            lo,hi=date_interval(delta)
            rows.append(dict(cohort=cohort,name=name,regime=regime,known_net=a.net.sum(),unknown=a.unknown.sum(),
                       trades=a.n.sum(),starts=(a.start>=0).sum(),common=ok.sum(),vs_active_tree=delta.sum(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/"nn_summary.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"nn_diagnostics.csv",index=False)

if __name__=="__main__":
    run()
