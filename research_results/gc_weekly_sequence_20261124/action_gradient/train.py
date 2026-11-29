"""Weekly direct counterfactual action gradients and a matched ordinary-EV control."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
CONFIGS = {
    "direct25": ("policy", .25, 1.5, 2411),
    "direct50": ("policy", .50, 1.5, 2411),
    "direct75": ("policy", .75, 1.5, 2411),
    "direct_free": ("policy", None, 1.5, 2411),
    "equal50": ("policy", .50, 1., 2411),
    "ev": ("ev", None, 1., 2411),
    "direct50_seed2": ("policy", .50, 1.5, 6112),
    "ev_seed2": ("ev", None, 1., 6112),
    "widecap50": ("policy", .50, 1.5, 2411),
    "loss15_50": ("policy", .50, 1.5, 2411),
}


def normalize(raw, cutoff):
    old = raw[:cutoff].reshape(-1,raw.shape[-1])
    quartile = np.nanquantile(old,[.25,.5,.75],axis=0)
    center = np.nan_to_num(quartile[1]).astype(np.float32)
    width = quartile[2]-quartile[0]
    std = np.nanstd(old,axis=0)
    scale = np.where(width>1e-4,width,np.where(std>1e-4,std,1)).astype(np.float32)
    present = np.isfinite(raw)
    shifted = np.clip(np.where(present,(raw-center)/scale,0),-8,8)
    return np.concatenate([shifted,present],axis=-1).astype(np.float32)


class Market:
    def __init__(self):
        self.meta = pd.read_parquet(RUN/"data/meta.parquet")
        self.folds = json.loads((RUN/"data/folds.json").read_text())
        first = self.folds[0]
        dates = self.meta.date.astype(str).to_numpy()
        self.warm = np.searchsorted(dates,"2025-10-27")
        self.inner_stop = np.searchsorted(self.meta.signal_ns,self.meta.signal_ns.iat[self.warm]-1800*10**9)
        assert self.meta.label_available_ns.iloc[:self.inner_stop].max()<self.meta.signal_ns.iat[self.warm]
        self.warm_fold = dict(fold_id=-1,test_start="2025-10-27",train_stop=self.inner_stop,
                              test_start_idx=self.warm,test_stop=first["train_stop"])
        with np.load(RUN/"data/arrays.npz") as bank, np.load(RUN/"path/bricks.npz") as brick:
            self.ids = bank["origin_id"]
            np.testing.assert_array_equal(self.ids,self.meta.origin_id)
            np.testing.assert_array_equal(self.ids,brick["origin_id"])
            seq = brick["seq"]
            assert seq.shape==(len(self.ids),24,14) and np.all(seq[:,-1,-1]==1)
            self.seq = torch.from_numpy(normalize(seq,self.inner_stop))
            context = normalize(bank["static"],self.inner_stop)
            scores = bank["p_break"].ravel()
            self.context = torch.from_numpy(np.column_stack([context,np.nan_to_num(2*scores-1),
                                                            np.isfinite(scores)]).astype(np.float32))
            cash = np.column_stack([bank["cash_follow"],bank["cash_invert"]]).astype(np.float32)
        self.valid = np.isfinite(cash).all(axis=1)
        assert np.array_equal(np.isfinite(cash[:,0]),np.isfinite(cash[:,1]))
        self.cash = torch.from_numpy(cash)
        self.u = torch.from_numpy(np.tanh(cash/4))


class Controller(nn.Module):
    def __init__(self,channels,context):
        super().__init__()
        self.sequence = nn.LSTM(channels,12,batch_first=True)
        self.context = nn.Sequential(nn.Linear(context,24),nn.LayerNorm(24),nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(36,24),nn.LayerNorm(24),nn.SiLU(),nn.Dropout(.10),nn.Linear(24,2))

    def forward(self,seq,snapshot):
        _,(history,_) = self.sequence(seq)
        return self.combine(torch.cat([history[-1],self.context(snapshot)],dim=1))


def distribution(raw):
    """Three-action softmax factored into participation and direction conditional on it."""
    take = raw[:,0]
    side = raw[:,1]
    scores = torch.stack([take+F.logsigmoid(side),take+F.logsigmoid(-side),torch.zeros_like(take)],dim=1)
    return scores.softmax(dim=1)


def update(net,opt,market,indices,mode,quota,keep_winners,lagrange):
    y = market.u[indices]
    raw = net(market.seq[indices],market.context[indices])
    if mode=="ev":
        loss = F.mse_loss(raw,y)
        terms = [loss.item(),0.,0.,0.,0.,np.nan]
    else:
        prob = distribution(raw)
        utility = torch.cat([y,torch.zeros_like(y[:,:1])],dim=1)
        delta = (prob*(utility-y[:,:1])).sum(1)
        original_win = y[:,0]>0
        saved = (delta*(~original_win)).mean()
        retained = (delta*original_win).mean()
        participation = prob[:,:2].sum(1).mean()
        loss = -saved - keep_winners*retained
        if quota is not None:
            error = participation-quota
            loss = loss+lagrange*error+2.*error.square()
        # Small entropy keeps all three actions trainable near the start of each fold.
        loss = loss+.005*(prob*torch.log(prob.clamp(min=1e-9))).sum(1).mean()
        terms = [loss.item(),saved.item(),retained.item(),participation.item(),lagrange,delta.mean().item()]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(),2.)
    opt.step()
    return (*terms,float(norm))


@torch.inference_mode()
def forecast(net,market,which,mode):
    net.eval()
    chunks = []
    for offset in range(0,len(which),512):
        ids = which[offset:offset+512]
        raw = net(market.seq[ids],market.context[ids])
        if mode=="policy":
            p = distribution(raw)
            active = p[:,0]+p[:,1]
            take_score = raw[:,0]
            direction = torch.where(p[:,0]>=p[:,1],1,-1)
            free = torch.where(p.argmax(1)==2,0,direction)
        else:
            active = torch.full_like(raw[:,0],float("nan"))
            take_score = torch.max(raw,dim=1).values
            direction = torch.where(raw[:,0]>=raw[:,1],1,-1)
            free = torch.where(take_score>0,direction,0)
        chunks.append(torch.stack([take_score,direction,free,active],1).numpy())
    return np.concatenate(chunks)


def run(name,market,folder=None,tail_share=0.):
    mode,quota,keep,seed = CONFIGS[name]
    destination = (HERE/"models" if folder is None else folder)/name
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/"complete.json").exists():
        print(name,"already complete",flush=True)
        return
    scale = 12. if name=="widecap50" else 4.
    downside = 1.5 if name=="loss15_50" else 1.
    transformed = torch.from_numpy(np.tanh(market.cash.numpy()/scale))
    if tail_share:
        if not 0 < tail_share <= 1:
            raise ValueError('The dollar component must be between zero and one.')
        transformed=(1-tail_share)*transformed+tail_share*market.cash/scale
    market.u = torch.where(transformed<0,downside*transformed,transformed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Controller(market.seq.shape[-1],market.context.shape[-1])
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    prev_stop = 0
    lagrange = 0.
    history = []
    forecasts = []
    learning = []
    when = time.monotonic()
    for fold in [market.warm_fold,*market.folds]:
        j = int(fold["fold_id"])
        stop = fold["train_stop"]
        current = np.arange(fold["test_start_idx"],fold["test_stop"])
        assert market.meta.label_available_ns.iloc[:stop].max()<market.meta.signal_ns.iloc[current[0]]
        new = np.arange(prev_stop,stop)
        new = new[market.valid[new]]
        old = np.flatnonzero(market.valid[:prev_stop])
        sample = rng.choice(old,size=min(len(new),len(old)),replace=False)
        pool = np.r_[new,sample]
        for epoch in range(6 if j<0 else 3):
            net.train()
            order = rng.permutation(pool)
            records = []
            for start in range(0,len(order),256):
                idx = order[start:start+256]
                records.append(update(net,opt,market,idx,mode,quota,keep,lagrange))
            mean = np.mean(records,axis=0)
            if quota is not None:
                lagrange = float(np.clip(lagrange+.5*(mean[3]-quota),-2,2))
            learning.append(dict(fold_id=j,epoch=epoch+1,new=len(new),replay=len(sample),loss=mean[0],
                                 uplift_original_nonwins=mean[1],uplift_original_wins=mean[2],
                                 soft_active=mean[3],lagrange=mean[4],bounded_uplift=mean[5],gradient_norm=mean[6]))
        pred = forecast(net,market,current,mode)
        out = pd.DataFrame(dict(origin_id=market.ids[current],fold_id=j,fold=fold["test_start"],variant=name,
                                score=pred[:,0],direction=pred[:,1].astype(int),free_action=pred[:,2].astype(int),
                                soft_active=pred[:,3]))
        if j>=0:
            prior = pd.concat(history[-4:],ignore_index=True)
            assert pd.to_datetime(prior.fold).max()<pd.Timestamp(fold["test_start"])
            for value in [.25,.5,.75]:
                key = str(round(100*value))
                threshold = float(np.quantile(prior.score,1-value))
                out["threshold"+key] = threshold
                out["action"+key] = np.where(out.score>=threshold,out.direction,0)
            forecasts.append(out)
        history.append(out[["fold","origin_id","score"]].copy())
        prev_stop = stop
        if j in [-1,0,10,21,32,43]:
            print(name,fold["test_start"],"elapsed",round(time.monotonic()-when),flush=True)
    result = pd.concat(forecasts,ignore_index=True)
    assert len(result)==44200 and result.origin_id.is_unique and result.fold_id.nunique()==44
    result.to_parquet(destination/"predictions.parquet",index=False)
    pd.concat(history[:1],ignore_index=True).to_parquet(destination/"warmup.parquet",index=False)
    pd.DataFrame(learning).to_csv(destination/"learning.csv",index=False)
    torch.save(net.state_dict(),destination/"final.pt")
    (destination/"complete.json").write_text(json.dumps(dict(variant=name,mode=mode,quota=quota,keep=keep,
        seed=seed,n=len(result),folds=44,utility_scale=scale,downside=downside,tail_share=tail_share,elapsed_seconds=time.monotonic()-when,
        parameters=sum(p.numel() for p in net.parameters())),indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants",nargs="+",choices=CONFIGS,default=list(CONFIGS))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    market = Market()
    print("resolved CPU threads",torch.get_num_threads(),"warmup stop",market.inner_stop,flush=True)
    for name in args.variants:run(name,market)


if __name__ == "__main__":
    main()
