"""Expanding, prequential weekly LSTM training. Only completed previous weeks tune decisions."""
import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from network import MarketLSTM, RECIPES, tasks


HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("GC_WEEKLY_LSTM_DATA",str(HERE.parent/"data")))
EPOCHS = (2,4,6)
SEED = 9061
NS30M = 1800_000_000_000
OUT = ["p_break","reach5","p_reach","reach30","dir5","p_follow","dir30","ev_follow","ev_invert"]


class Data:
    def __init__(self):
        arrays = np.load(DATA/"arrays.npz")
        self.seq = arrays["seq"].astype(np.float32,copy=False)
        self.static = arrays["static"].astype(np.float32,copy=False)
        self.external = arrays["p_break"].ravel().astype(np.float32)
        self.meta = pd.read_parquet(DATA/"meta.parquet").reset_index(drop=True)
        self.ids = arrays["origin_id"]
        assert np.array_equal(self.ids,self.meta.origin_id) and self.meta.signal_ns.is_monotonic_increasing
        assert self.seq.shape[:2] == (len(self.meta),60)
        self.scale = self.meta.scale.to_numpy(np.float32)
        self.scale_tensor = torch.from_numpy(self.scale.copy())
        self.targets = [torch.tensor(arrays["y_break"].reshape(-1),dtype=torch.float32),
                        torch.tensor(arrays["y_reach"],dtype=torch.float32),
                        torch.tensor(arrays["y_dir"],dtype=torch.float32),
                        torch.tensor(np.column_stack([arrays["cash_follow"],arrays["cash_invert"]])/self.scale[:,None],dtype=torch.float32)]
        for y in self.targets[:3]:
            assert ((y.isnan()) | (y==0) | (y==1)).all()
        assert not np.isinf(self.seq).any() and not np.isinf(self.static).any()
        self.set_external(self.external)
        self.exp_labels = np.column_stack([self.targets[0].numpy(),self.targets[1].numpy(),
                                           self.targets[2].numpy(),self.targets[3].numpy()*self.scale[:,None]])
        folds = json.loads((DATA/"folds.json").read_text(encoding="utf-8"))
        if isinstance(folds,dict):
            folds = folds["folds"]
        self.folds = [dict(f,tag=f["test_start"][:10]) for f in folds]
        self.date = self.meta.date.astype(str).to_numpy()
        first = self.folds[0]
        valid_start = int(np.searchsorted(self.date,"2025-10-27"))
        calibration_stop = np.searchsorted(self.meta.signal_ns, self.meta.signal_ns.iloc[valid_start]-NS30M,side="left")
        self.inner = dict(tag="2025-10-27",test_start="2025-10-27",fold_id=-1,
                          train_stop=int(calibration_stop),test_start_idx=valid_start,test_stop=int(first["train_stop"]))
        self.symbols = self.meta.groupby(["date","scale","family"],sort=False).ngroup().to_numpy()
        self.days = self.meta.groupby("date",sort=False).ngroup().to_numpy()

    def set_external(self,probs):
        self.scope=np.isfinite(probs)
        p=np.clip(np.nan_to_num(probs,nan=.5),.005,.995)
        self.p=torch.tensor(np.column_stack([np.log(p/(1-p)),self.scope]).astype(np.float32))

    def set_teacher(self,recipe):
        if recipe.teacher_source=="trees":
            self.set_external(self.external)
        else:
            source=pd.read_parquet(HERE/"own_break_teacher.parquet").set_index("origin_id")
            self.set_external(source.loc[self.ids,"p_break_lstm"].to_numpy(np.float32))

    def day_weights(self, stop, first=0):
        present = self.meta.iloc[first:stop]
        count = present.groupby(["date","scale","family"]).origin_id.transform("count")
        groups = present[["date","scale","family"]].drop_duplicates().groupby("date").size()
        weight = 1/(count * present.date.map(groups))
        return torch.tensor((weight/weight.mean()).to_numpy(np.float32))

    def history_start(self,fold,recipe):
        if recipe.past_weeks:
            lower=pd.Timestamp(fold["tag"])-pd.Timedelta(weeks=recipe.past_weeks)
            return int(np.searchsorted(self.date, lower.strftime("%Y-%m-%d")))
        return 0

    def normalized(self,fold,start=0,end=None,history_first=0):
        # Each normalized value has a finite-value indicator. Unsupported minutes
        # remain represented as real elapsed time with an explicit zero support flag.
        stop = fold["train_stop"]
        end = fold["test_stop"] if end is None else end
        key=fold["tag"]+(f"-from-{history_first}" if history_first else "")
        cache = HERE/"normalization"/(key+".npz")
        if cache.exists():
            with np.load(cache) as learned:
                assert int(learned["train_stop"])==stop
                loc,span,sloc,sspan = [learned[k] for k in ["loc","span","sloc","sspan"]]
        else:
            cache.parent.mkdir(exist_ok=True)
            q = np.nanquantile(self.static[history_first:stop],[.25,.5,.75],axis=0)
            std = np.nanstd(self.static[history_first:stop],axis=0)
            loc = np.nan_to_num(q[1],nan=0).astype(np.float32)
            span = np.where(q[2]-q[0]>1e-5,q[2]-q[0],np.where(std>1e-5,std,1)).astype(np.float32)
            # A deterministic bounded training-only subsample estimates minute scale.
            rng = np.random.default_rng(2013)
            train_n=stop-history_first
            sys = self.seq[history_first+rng.choice(train_n,min(4096,train_n),replace=False),:,:-1]
            sq = np.nanquantile(sys,[.25,.5,.75],axis=(0,1))
            sstd = np.nanstd(sys,axis=(0,1))
            sloc = np.nan_to_num(sq[1],nan=0).astype(np.float32)
            sspan = np.where(sq[2]-sq[0]>1e-5,sq[2]-sq[0],np.where(sstd>1e-5,sstd,1)).astype(np.float32)
            temporary=cache.with_name(cache.stem+f".{os.getpid()}.tmp.npz")
            np.savez(temporary,loc=loc,span=span,sloc=sloc,sspan=sspan,train_stop=stop)
            os.replace(temporary,cache)
        def normalize(a, center, scale):
            return np.clip(np.nan_to_num((a-center)/scale,nan=0),-8,8)
        v = self.static[start:end]
        x = torch.from_numpy(np.column_stack([normalize(v,loc,span),np.isfinite(v)]).astype(np.float32))
        u = self.seq[start:end,:,:-1]
        s = torch.from_numpy(np.concatenate([normalize(u,sloc,sspan),np.isfinite(u),self.seq[start:end,:,-1:]],axis=2).astype(np.float32))
        assert torch.isfinite(s).all() and torch.isfinite(x).all()
        return s,x


def predict(net,s,x,p,start,end,scales,batch=512):
    net.eval()
    chunks=[]
    with torch.inference_mode():
        for lo in range(start,end,batch):
            hi = min(end,lo+batch)
            values=net(s[lo:hi],x[lo:hi],p[lo:hi])
            event,reach,direction,cash = values[:4]
            pred = torch.cat([event.sigmoid()[:,None],reach.sigmoid(),direction.sigmoid(),cash],dim=1).cpu().numpy()
            pred[:,-2:] *= scales[lo:hi,None]
            if len(values)>4:
                pred=np.column_stack([pred,values[4].sigmoid().cpu().numpy()])
            chunks.append(pred)
    return np.concatenate(chunks)


def binary_loss(actual,prob):
    known = np.isfinite(actual)
    if known.sum()<1:
        return np.nan
    target=actual[known]
    p=np.clip(prob[known],1e-6,1-1e-6)
    return float(np.mean(-target*np.log(p)-(1-target)*np.log1p(-p)))


def cut(pred,actual):
    # Five symmetric fixed confidence thresholds, chosen solely on the previous
    # forecast week. Coverage >=50% known cash slots. Always submit when c=0.
    p=pred[:,-1] if pred.shape[1]>len(OUT) else pred[:,5]
    cash0,cash1=actual[:,-2],actual[:,-1]
    known=np.isfinite(cash0)&np.isfinite(cash1)
    utility=[]
    for gap in [0,.01,.025,.05,.10]:
        takes=np.abs(p-.5)>=gap
        cash=np.where(takes,np.where(p>=.5,cash0,cash1),0)
        if known.any() and takes[known].mean()>=.5:
            utility.append((cash[known].sum(),-gap))
    return float(-max(utility)[1]) if utility else 0.


@contextmanager
def recipe_lock(name):
    directory=HERE/"coordination"
    directory.mkdir(exist_ok=True)
    with (directory/(name+".lock")).open("a+b") as handle:
        if not handle.tell():
            handle.write(b"1");handle.flush()
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError:
                    time.sleep(2)
            try: yield
            finally:
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def fit_one(data,recipe,fold,previous,seed,device="cpu"):
    receipt=HERE/"runs"/recipe.name/fold["tag"]/"receipt.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    with recipe_lock(recipe.name):
        return fit_under_lock(data,recipe,fold,previous,seed,device)


def claim_complete_recipe(name):
    """Duplicate coordinators can advance to independent work while one owns a full fit."""
    import psutil
    own=psutil.Process()
    with recipe_lock("owner_"+name):
        pointer=HERE/"coordination"/(name+".owner.json")
        if pointer.exists():
            old=json.loads(pointer.read_text())
            try:
                holder=psutil.Process(old["pid"])
                if holder.pid!=own.pid and abs(holder.create_time()-old["started"])<.01:
                    print("Full recipe",name,"already running in PID",holder.pid,flush=True)
                    return False
            except psutil.NoSuchProcess:
                pass
        pointer.write_text(json.dumps({"pid":own.pid,"started":own.create_time()}))
    return True


def fit_under_lock(data,recipe,fold,previous,seed,device="cpu"):
    path=HERE/"runs"/recipe.name/fold["tag"]
    path.mkdir(parents=True,exist_ok=True)
    receipt=path/"receipt.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    started=time.perf_counter()
    stop,test,end = [int(fold[k]) for k in ["train_stop","test_start_idx","test_stop"]]
    assert 0<stop<=test<end
    assert int(data.meta.signal_ns.iloc[stop-1])+NS30M < int(data.meta.signal_ns.iloc[test])
    first=data.history_start(fold,recipe)
    assert first<stop
    s,x = data.normalized(fold,history_first=first)
    if s.shape[1]<recipe.history_minutes:
        raise ValueError("Requested sequence length exceeds available raw minutes.")
    s=s[:,-recipe.history_minutes:].to(device); x=x.to(device)
    local_p=data.p.to(device)
    target_tensors=[v.to(device) for v in data.targets]
    local_scale=data.scale_tensor.to(device)
    w=(torch.ones(stop-first) if recipe.flat_weight else data.day_weights(stop,first)).to(device)
    metric="cash_side_ll" if recipe.trade_target else "side15_ll"
    chosen_epoch=EPOCHS[0] if previous is None else min(EPOCHS,key=lambda e:previous["by_epoch"][str(e)][metric])
    selected_gap=0. if previous is None else previous["by_epoch"][str(chosen_epoch)]["gap"]
    torch.manual_seed(seed)
    random=np.random.default_rng(seed)
    net=MarketLSTM(s.shape[2],x.shape[1],recipe).to(device)
    optimizer=torch.optim.AdamW(net.parameters(), lr=recipe.lr,weight_decay=.005)
    history=[]; guesses=[]; summary={}; grad_report=[]
    for epoch in range(1,max(EPOCHS)+1):
        net.train()
        lr=recipe.lr*(.5**((epoch-1)//recipe.lr_period) if recipe.step_lr else 1)
        for group in optimizer.param_groups: group["lr"]=lr
        order=first+random.permutation(stop-first)
        batches=[]; norms=[]
        for start in range(0,len(order),recipe.batch):
            idx=order[start:start+recipe.batch]
            optimizer.zero_grad(set_to_none=True)
            y=[v[idx] for v in target_tensors]
            outputs=net(s[idx],x[idx],local_p[idx])
            terms=tasks(outputs,y,w[idx-first],recipe,local_scale[idx])
            if start==0 and epoch==1:
                # Relative pressure on shared representation for this initial batch.
                shared=net.trunk[0].weight
                grad_report=[float(torch.autograd.grad(t,shared,retain_graph=True)[0].norm()) for t in terms]
            sum(terms).backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),4)))
            optimizer.step()
            batches.append([float(t.detach()) for t in terms])
        history.append(dict(epoch=epoch,lr=lr,loss=np.mean(batches,axis=0).tolist(),grad_norm=float(np.mean(norms))))
        if epoch in EPOCHS:
            forecasts=predict(net,s,x,local_p,test,end,data.scale)
            guesses.append(forecasts)
            targets=data.exp_labels[test:end]
            summary[str(epoch)]=dict(side15_ll=binary_loss(targets[:,5],forecasts[:,5]),
                break_ll=binary_loss(targets[:,0],forecasts[:,0]),reach15_ll=binary_loss(targets[:,2],forecasts[:,2]),
                gap=cut(forecasts,targets),support=int(np.isfinite(targets[:,5]).sum()))
            if recipe.trade_target:
                diff=targets[:,-2]-targets[:,-1]
                cash_side=np.where(abs(diff)>1e-6,diff>0,np.nan)
                summary[str(epoch)]["cash_side_ll"]=binary_loss(cash_side,forecasts[:,-1])
            if epoch==chosen_epoch:
                torch.save(dict(state=net.state_dict(),recipe=recipe.config(),epoch=epoch,seq_size=s.shape[2],
                    static_size=x.shape[1],normalization=fold["tag"],history_first=first),path/"weights.pt")
    pred_tmp=path/"outputs.tmp.npz"
    columns=OUT+["p_trade"] if recipe.trade_target else OUT
    np.savez_compressed(pred_tmp,probs=np.stack(guesses),origin_id=data.ids[test:end],columns=columns)
    os.replace(pred_tmp,path/"outputs.npz")
    info=dict(test_start=fold["tag"],fold_id=fold["fold_id"],train_stop=stop,test_start_idx=test,test_stop=end,
        train_max_ns=int(data.meta.signal_ns.iloc[stop-1]),first_test_ns=int(data.meta.signal_ns.iloc[test]),train_first=first,
        recipe=recipe.config(),parameters=sum(c.numel() for c in net.parameters()),seed=seed,device=device,
        epoch=chosen_epoch,gap=selected_gap,selection_source=None if previous is None else previous["test_start"],
        first_batch_shared_gradient_norm=grad_report,train_history=history,by_epoch=summary,wall_seconds=time.perf_counter()-started)
    tmp=path/"receipt.tmp.json"
    tmp.write_text(json.dumps(info,indent=2),encoding="utf-8")
    os.replace(tmp,receipt)
    print(recipe.name,fold["tag"],"known",summary[str(chosen_epoch)]["support"],"epoch",chosen_epoch,
          "ll",round(summary[str(chosen_epoch)]["side15_ll"],4),"s",round(info["wall_seconds"],1),flush=True)
    return info


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+",default=list(RECIPES))
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--seed",type=int,default=SEED)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--limit",type=int,default=99)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data=Data()
    for key in args.configs:
        config=RECIPES[key]
        if len(data.folds)==44 and args.limit>=44 and not claim_complete_recipe(key):
            continue
        data.set_teacher(config)
        previous=None
        for fold in [data.inner,*data.folds[:args.limit]]:
            previous=fit_one(data,config,fold,previous,args.seed+config.seed_offset,args.device)


if __name__=="__main__": main()
