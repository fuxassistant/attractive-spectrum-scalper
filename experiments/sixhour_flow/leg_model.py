"""Compare ordered, order-shuffled, pooled and last-partial views at identical events."""
import argparse
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from .legs import LEG,SCALES,NLEGS
from .features import OUT
from .event_models import GEOM,read
from .models import encode,TRAIN_END,partition

CASH=("with_fixed","against_fixed","with_runner","against_runner")
TAGS=(*CASH,"pace","favourable","adverse")
STATIC=GEOM+["dwell_dist","dwell_offset","dwell_visits","volume_dist","volume_offset","volume_visits",
             "w60_signed","w60_efficiency","w60_activity","w60_spread_churn","book_now","book60"]
WIDTH=18


class Trader(nn.Module):
    def __init__(self,style,token_width,static_width):
        super().__init__()
        self.style=style
        self.scales=nn.Embedding(len(SCALES),3)
        self.cell=nn.GRUCell(token_width+3,WIDTH) if style in ("ordered","scramble") else nn.Linear(token_width+3,WIDTH)
        self.head=nn.Sequential(nn.Linear(4*WIDTH+static_width,40),nn.SiLU(),nn.Linear(40,len(TAGS)))

    def forward(self,x,valid,state):
        b,s,k,f=x.shape
        e=self.scales(torch.arange(s,device=x.device)).view(1,s,1,3).expand(b,s,k,3)
        z=torch.cat((x,e),dim=-1).reshape(b*s,k,-1)
        mask=valid.reshape(b*s,k,1)
        if self.style in ("ordered","scramble"):
            h=x.new_zeros((b*s,WIDTH))
            for j in range(k):
                candidate=self.cell(z[:,j],h)
                h=torch.where(mask[:,j],candidate,h)
        elif self.style=="last":
            h=torch.tanh(self.cell(z[:,-1]))*mask[:,-1]
        else:
            h=(torch.tanh(self.cell(z))*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
        return self.head(torch.cat([state,h.reshape(b,s*WIDTH)],dim=1))


def inputs(f):
    arrays=[];stamps=[]
    for p in sorted(LEG.glob("*.npz")):
        with np.load(p) as z:
            arrays.append(z["tokens"]);stamps.append(z["decision_ns"])
    x=np.concatenate(arrays)
    assert np.array_equal(f.decision_ns,np.concatenate(stamps))
    valid=np.isfinite(x[:,:,:,0])
    train=f.date.lt(TRAIN_END).to_numpy()
    ref=x[train][valid[train]].astype("float64")
    mu=np.nanmedian(ref,axis=0)
    lo,hi=np.nanquantile(ref,[.003,.997],axis=0)
    sd=np.clip(np.nanstd(np.clip(ref,lo,hi),axis=0),.01,None)
    x=np.clip((np.clip(x,lo,hi)-mu)/sd,-12,12)
    x=np.nan_to_num(x,nan=0.).astype("float32")
    static=encode(f,STATIC).astype("float32")
    micro=pd.concat([pd.read_parquet(p,columns=["uid","pace12_s"]) for p in sorted((OUT/"micro").glob("*.parquet"))])
    pace=f[["uid"]].merge(micro,on="uid",validate="one_to_one",how="left").pace12_s.to_numpy()
    assert len(micro)==len(f)
    ys=[np.clip(f[f"y_{tag}_100_cash"].to_numpy(),-25,25) for tag in CASH]
    status=f.y_with_fixed_100_status
    ys.extend((np.log1p(pace),status.eq(1).astype(float).where(status>=0).to_numpy(),
               status.eq(2).astype(float).where(status>=0).to_numpy()))
    y=np.column_stack(ys)
    my=np.nanmean(y[train,:5],axis=0);sy=np.maximum(.01,np.nanstd(y[train,:5],axis=0))
    y[:,:5]=(y[:,:5]-my)/sy
    return x,valid,static,y,my,sy


def randomized(x,valid,stamp):
    # Reorder the five older physical legs, keep the current partial at the right edge.
    take=np.empty((len(x),NLEGS),dtype="int64")
    for i,now in enumerate(stamp):
        rng=np.random.default_rng(int(now)^89417613)
        take[i]=np.r_[rng.permutation(NLEGS-1),NLEGS-1]
    return (np.take_along_axis(x,take[:,None,:,None],axis=2),
            np.take_along_axis(valid,take[:,None,:],axis=2))


def learn(net,optim,data,idx,epochs,rng):
    x,mask,state,y,known=data
    net.train()
    for _ in range(epochs):
        rows=rng.permutation(idx)
        for block in np.array_split(rows,max(1,int(np.ceil(len(rows)/384)))):
            pred=net(x[block],mask[block],state[block])
            r=(pred[:,:5]-y[block,:5])**2
            c=nn.functional.binary_cross_entropy_with_logits(pred[:,5:],y[block,5:],reduction="none")
            all_loss=torch.cat((r,c),dim=1)*known[block]
            loss=(all_loss.sum(dim=0)/known[block].sum(dim=0).clamp_min(1)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            optim.step()


@torch.no_grad()
def predict(net,data,idx,my,sy):
    x,mask,state,_,_=data
    net.eval()
    batch=[]
    for ids in np.array_split(idx,max(1,int(np.ceil(len(idx)/512)))):
        p=net(x[ids],mask[ids],state[ids])
        batch.append(torch.cat((p[:,:5],p[:,5:].sigmoid()),dim=1).numpy())
    result=np.concatenate(batch)
    result[:,:5]=result[:,:5]*sy+my
    return result


def run(styles,seeds,refresh=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    f=read()
    xs,valid,state,y,my,sy=inputs(f)
    dates=f.date.to_numpy();weeks=pd.to_datetime(f.date).dt.to_period("W").astype(str).to_numpy()
    test=dates>=TRAIN_END
    known=np.isfinite(y)
    labels=torch.from_numpy(np.nan_to_num(y).astype("float32"))
    s=torch.from_numpy(state);k=torch.from_numpy(known.astype("float32"))
    for style in styles:
        xx,vv=randomized(xs,valid,f.decision_ns) if style=="scramble" else (xs,valid)
        data=(torch.from_numpy(xx.copy()),torch.from_numpy(vv.copy()),s,labels,k)
        for seed in seeds:
            dest=OUT/f"legseq_{style}_{seed}.parquet"
            if dest.exists() and not refresh:continue
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            net=Trader(style,xx.shape[-1],state.shape[-1])
            optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.015)
            learn(net,optim,data,np.flatnonzero(~test),6,rng)
            pred=predict(net,data,np.flatnonzero(test),my,sy)
            out=pd.DataFrame(pred,columns=[tag+"_frozen" for tag in TAGS])
            update=np.full_like(pred,np.nan)
            offset=np.flatnonzero(test)[0];last=None
            opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.015)
            for week in np.unique(weeks[test]):
                ix=np.flatnonzero((weeks==week)&test)
                bound=dates[ix[0]]
                if last is not None:
                    hist=np.flatnonzero(dates<last)
                    replay=rng.choice(hist,min(1024,len(hist)),replace=False)
                    fresh=np.flatnonzero((dates>=last)&(dates<bound))
                    train=np.r_[fresh,replay]
                    assert f.maturity.iloc[train].max()<f.decision_ns.iloc[ix].min()
                    learn(net,opt,data,train,2,rng)
                update[ix-offset]=predict(net,data,ix,my,sy)
                last=bound
            out=pd.concat([out,pd.DataFrame(update,columns=[tag+"_week" for tag in TAGS])],axis=1)
            out.insert(0,"uid",f.loc[test,"uid"].to_numpy())
            out.to_parquet(dest,index=False)
            print(style,seed,len(out),flush=True)
        del data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--styles",nargs="+",default=["last","pooled","ordered","scramble"])
    p.add_argument("--seeds",nargs="+",type=int,default=[2911,4931])
    p.add_argument("--refresh",action="store_true")
    a=p.parse_args()
    run(a.styles,a.seeds,a.refresh)
